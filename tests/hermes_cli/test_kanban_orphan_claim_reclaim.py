"""Orphan claim reclaim: a ``running`` card with ``worker_pid IS NULL`` and a dead
claim-lock pid must not hold a ``max_in_progress`` slot until its 1h claim TTL.

Incident (2027-01-02): t_ee32c772 was claimed at 15:50:33 with ``claim_lock=gx10:3895087``
and no ``spawned``/``worker_bound`` event; ``worker_pid`` stayed NULL. The crash sweep
needs ``worker_pid IS NOT NULL`` and ``release_stale_claims`` needs ``claim_expires < now``,
so the card filled one of ``max_in_progress=3`` for 60 minutes and a ready card behind it
could not be dispatched.

Gates under test (``kanban_db_dispatch.reclaim_orphan_claims``), all required:
  G1  ``status='running'`` and ``worker_pid IS NULL``;
  G2  host-local ``claim_lock`` whose pid is gone;
  G3  ``last_heartbeat_at`` NULL or older than ``DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS``;
  G4  claim older than ``_resolve_crash_grace_seconds()``.
Plus: a live session naming the card keeps it (claim EXTENDED, not reclaimed), an owner
receipt that must hold it keeps it, and the normal ``worker_pid`` path is untouched.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

HOST = kb._claimer_id().split(":", 1)[0]


def _dead_pid(base: int = 3_800_000) -> int:
    """A pid that does not exist (so /proc/<pid> is absent), like a reaped one-shot CLI."""
    pid = base
    while psutil.pid_exists(pid) or os.path.exists(f"/proc/{pid}"):
        pid += 1
    return pid


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME; default crash grace (30s) — tests rewind started_at."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(home):
    with kbc.connect() as c:
        yield c


def _orphan_claim(conn, *, tid_title="orphan", lock_pid=None, started_ago=9999,
                  heartbeat_ago=None, claimer=None, claim_ttl=None) -> str:
    """Create a card claimed with a dead lock pid and no worker bound (worker_pid NULL)."""
    lock_pid = _dead_pid() if lock_pid is None else lock_pid
    tid = kb.create_task(conn, title=tid_title, assignee="w")
    claimer = claimer or f"{HOST}:{lock_pid}"
    assert kb.claim_task(conn, tid, claimer=claimer, ttl_seconds=claim_ttl) is not None
    if started_ago:
        conn.execute(
            "UPDATE tasks SET started_at = ? WHERE id = ?",
            (int(time.time()) - started_ago, tid),
        )
        conn.execute(
            "UPDATE task_runs SET started_at = ? WHERE task_id = ?",
            (int(time.time()) - started_ago, tid),
        )
    if heartbeat_ago is not None:
        conn.execute(
            "UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?",
            (int(time.time()) - heartbeat_ago, tid),
        )
    conn.commit()
    row = conn.execute(
        "SELECT status, worker_pid, claim_lock FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["status"] == "running" and row["worker_pid"] is None
    return tid


def _seed_state_db(home: Path, rows: list[tuple[str, float, str]]) -> None:
    """Minimal ``state.db`` with the ``messages`` columns the session check reads."""
    db = sqlite3.connect(str(home / "state.db"))
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS messages "
            "(session_id TEXT, timestamp REAL, content TEXT)"
        )
        db.executemany("INSERT INTO messages (session_id, timestamp, content) VALUES (?,?,?)", rows)
        db.commit()
    finally:
        db.close()


def _event_kinds(conn, tid):
    return [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,)).fetchall()]


# --------------------------------------------------------------------------- G1-G4
def test_orphan_claim_is_reclaimed_before_ttl(conn):
    tid = _orphan_claim(conn)
    before = conn.execute(
        "SELECT claim_expires, current_run_id FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert before["claim_expires"] > int(time.time()), "claim TTL is still in the future"

    assert kbd.reclaim_orphan_claims(conn) == 1

    row = conn.execute(
        "SELECT status, claim_lock, claim_expires, worker_pid, last_heartbeat_at "
        "FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["status"] == "ready"
    assert row["claim_lock"] is None and row["claim_expires"] is None
    assert row["worker_pid"] is None and row["last_heartbeat_at"] is None
    run = conn.execute(
        "SELECT status, outcome, error, metadata FROM task_runs WHERE id = ?",
        (before["current_run_id"],)).fetchone()
    assert run["status"] == "reclaimed" and run["outcome"] == "reclaimed"
    assert "orphan_claim" in run["error"]
    assert '"reason": "orphan_claim"' in (run["metadata"] or "").replace("'", '"') or \
        "orphan_claim" in (run["metadata"] or "")
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'reclaimed' "
        "ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
    assert ev is not None and '"orphan_claim"' in ev["payload"]
    # Booked as a non-success attempt so a claim->orphan->claim loop still trips the breaker.
    assert conn.execute(
        "SELECT consecutive_failures, last_failure_error FROM tasks WHERE id = ?", (tid,)
    ).fetchone()["consecutive_failures"] == 1


def test_lock_pid_alive_is_not_reclaimed(conn):
    """A claim issued by a process that is still running is not an orphan."""
    tid = _orphan_claim(conn, lock_pid=os.getpid())
    assert kbd.reclaim_orphan_claims(conn) == 0
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "running"


def test_foreign_host_lock_is_not_reclaimed(conn):
    tid = _orphan_claim(conn, claimer=f"some-other-host:{_dead_pid()}")
    assert kbd.reclaim_orphan_claims(conn) == 0
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "running"


def test_fresh_heartbeat_is_not_reclaimed(conn):
    tid = _orphan_claim(conn, heartbeat_ago=60)
    assert kbd.reclaim_orphan_claims(conn) == 0
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "running"


def test_stale_heartbeat_is_reclaimed(conn):
    stale = kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS + 120
    tid = _orphan_claim(conn, heartbeat_ago=stale)
    assert kbd.reclaim_orphan_claims(conn) == 1
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "ready"


def test_fresh_claim_within_crash_grace_is_not_reclaimed(conn):
    """G4: a claim younger than the crash grace may be a worker still binding its pid."""
    tid = _orphan_claim(conn, started_ago=0)
    assert kbd.reclaim_orphan_claims(conn) == 0
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "running"


def test_worker_pid_path_is_unchanged(conn, monkeypatch):
    """G1: a card with a worker_pid is never touched by the orphan sweep; the crash
    sweep still books it as crashed exactly as before."""
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    tid = kb.create_task(conn, title="worker", assignee="w")
    dead_pid = _dead_pid()
    assert kb.claim_task(conn, tid, claimer=f"{HOST}:{dead_pid}") is not None
    kbd._set_worker_pid(conn, tid, dead_pid)
    conn.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id = ?", (tid,))
    conn.commit()

    assert kbd.reclaim_orphan_claims(conn) == 0
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "running"
    assert tid in kbd.detect_crashed_workers(conn)
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] in (
        "ready", "blocked", "todo")


# ---------------------------------------------------- session-driven hand claim (mitigation)
def test_live_session_mentioning_card_extends_claim_instead_of_reclaiming(home, conn):
    tid = _orphan_claim(conn, claim_ttl=600)
    _seed_state_db(home, [("sess-orch", time.time() - 30, f"working on {tid} now")])
    before = conn.execute(
        "SELECT claim_expires, current_run_id FROM tasks WHERE id = ?", (tid,)).fetchone()

    assert kbd.reclaim_orphan_claims(conn) == 0

    after = conn.execute(
        "SELECT status, claim_expires, claim_lock FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert after["status"] == "running" and after["claim_lock"] is not None
    assert after["claim_expires"] > before["claim_expires"]
    run_expires = conn.execute(
        "SELECT claim_expires FROM task_runs WHERE id = ?", (before["current_run_id"],)).fetchone()[0]
    assert run_expires == after["claim_expires"]
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'claim_extended' "
        "ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
    assert ev is not None and "orphan_claim_session_active" in ev["payload"]
    assert "reclaimed" not in _event_kinds(conn, tid)


def test_session_mentioning_another_card_does_not_spare_this_one(home, conn):
    """The liveness binding is per card: another card's session says nothing about this one."""
    tid = _orphan_claim(conn)
    _seed_state_db(home, [("sess-other", time.time() - 30, "working on t_someothercard")])
    assert kbd.reclaim_orphan_claims(conn) == 1
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "ready"


def test_stale_session_mention_does_not_spare_the_card(home, conn):
    tid = _orphan_claim(conn)
    stale = time.time() - kbd.ORPHAN_CLAIM_SESSION_FRESH_SECONDS - 300
    _seed_state_db(home, [("sess-orch", stale, f"working on {tid}")])
    assert kbd.reclaim_orphan_claims(conn) == 1


def test_missing_state_db_still_reclaims(conn):
    """No state.db = no session evidence (never an exception in dispatch)."""
    tid = _orphan_claim(conn)
    assert kbd.reclaim_orphan_claims(conn) == 1
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "ready"


# ------------------------------------------------------- reclaim phase / cap semantics
def test_reclaim_phase_frees_slot_and_ready_card_spawns_same_tick(conn):
    """End-to-end: the orphan's slot is freed by the reclaim phase before the spawn
    budget is computed, so a ready card behind it dispatches in the same tick."""
    orphan = _orphan_claim(conn, tid_title="orphan-slot")
    ready = kb.create_task(conn, title="waiting", assignee="default")
    conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (ready,))
    conn.commit()

    spawns: list[str] = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 4242

    res = kbd.dispatch_once(
        conn, max_in_progress=1, max_spawn=1, failure_limit=3,
        spawn_fn=fake_spawn, board="default",
    )
    assert res.reclaimed >= 1
    assert conn.execute("SELECT status FROM tasks WHERE id = ?", (orphan,)).fetchone()["status"] == "ready"
    assert spawns == [ready]
    # The cap itself is unchanged: it still counts ``running`` cards, nothing else.
    assert kbd.count_running_tasks(conn) <= 1
