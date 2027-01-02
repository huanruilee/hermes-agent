"""block_task() classifies an untyped breaker block in place (#117363)."""
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _time_out_once(conn, tid: str) -> None:
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    started = int(time.time()) - 30
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (started, tid))
        conn.execute(
            "UPDATE task_runs SET started_at = ? "
            "WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
            (started, tid),
        )
    assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)


def test_typed_block_classifies_untyped_breaker_block(kanban_home, monkeypatch):
    """Two max_runtime timeouts park the card for a SPLIT (E, 2027-01-02): the
    breaker trip lands blocked untyped and the split pass classifies it in place
    as needs_input, with no extra status flap, synthetic run, or lost evidence.
    A breaker park from any other failure stays untyped for the supervisor's
    typed block to attach."""
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ceiling", assignee="worker", max_runtime_seconds=1)
        _time_out_once(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        _time_out_once(conn, tid)
        parked = kb.get_task(conn, tid)
        assert (parked.status, parked.block_kind, parked.block_recurrences) == ("blocked", "needs_input", 1)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert (kinds.count("blocked"), kinds.count("gave_up"), kinds.count("timed_out")) == (1, 1, 2)
        assert kinds.count("split_required") == 1
        assert len(kb.list_runs(conn, tid)) == 2

        # A non-timeout breaker park (crash failures) still lands UNTYPED; the
        # supervisor's typed block then classifies it in place without a status
        # flap, a synthetic run, or lost evidence.
        other = kb.create_task(conn, title="crash breaker", assignee="worker")
        kb.claim_task(conn, other)
        for _ in range(kb.DEFAULT_FAILURE_LIMIT):
            kbd._record_task_failure(conn, other, error="boom", outcome="crashed",
                                     release_claim=True, end_run=True)
        untyped = kb.get_task(conn, other)
        assert (untyped.status, untyped.block_kind) == ("blocked", None)
        cf = untyped.consecutive_failures
        err = untyped.last_failure_error

        assert kb.block_task(conn, other, reason="needs a human decision", kind="needs_input") is True

        after = kb.get_task(conn, other)
        assert (after.status, after.block_kind, after.block_recurrences) == ("blocked", "needs_input", 1)
        assert after.consecutive_failures == cf
        assert after.last_failure_error == err
        assert after.current_run_id is None
        kinds = [e.kind for e in kb.list_events(conn, other)]
        assert kinds.count("blocked") == 1
        assert kinds.count("gave_up") >= 1


def test_typed_block_still_refuses_typed_or_live_blocked_cards(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        parked = kb.create_task(conn, title="parked", assignee="worker", max_runtime_seconds=1)
        _time_out_once(conn, parked)
        _time_out_once(conn, parked)
        assert kb.get_task(conn, parked).status == "blocked"
        stale_run_id = conn.execute(
            "SELECT MAX(id) FROM task_runs WHERE task_id = ?", (parked,)).fetchone()[0]
        assert stale_run_id is not None
        # A worker asserting ownership of its (ended) run cannot re-classify a parked card.
        assert kb.block_task(conn, parked, reason="mine", kind="capability",
                             expected_run_id=stale_run_id) is False
        assert kb.get_task(conn, parked).block_kind == "needs_input"

        # Untyped breaker park (non-timeout): run-ownership refusal keeps kind NULL.
        untyped = kb.create_task(conn, title="untyped parked", assignee="worker")
        kb.claim_task(conn, untyped)
        for _ in range(kb.DEFAULT_FAILURE_LIMIT):
            kbd._record_task_failure(conn, untyped, error="boom", outcome="crashed",
                                     release_claim=True, end_run=True)
        stale_run_id = conn.execute(
            "SELECT MAX(id) FROM task_runs WHERE task_id = ?", (untyped,)).fetchone()[0]
        assert kb.block_task(conn, untyped, reason="mine", kind="needs_input",
                             expected_run_id=stale_run_id) is False
        assert kb.get_task(conn, untyped).block_kind is None

        typed = kb.create_task(conn, title="typed once", assignee="worker")
        kb.claim_task(conn, typed)
        assert kb.block_task(conn, typed, reason="decision", kind="needs_input") is True
        assert kb.block_task(conn, typed, reason="again", kind="capability") is False
        assert kb.get_task(conn, typed).block_kind == "needs_input"

        live = kb.create_task(conn, title="live run", assignee="worker")
        kb.claim_task(conn, live)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'blocked' WHERE id = ?", (live,))
        assert kb.block_task(conn, live, reason="race", kind="needs_input") is False
        assert kb.block_task(conn, live, reason="no kind") is False
        assert kb.get_task(conn, live).block_kind is None
