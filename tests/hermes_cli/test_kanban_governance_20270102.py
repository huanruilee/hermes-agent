"""Governance implementation card t_14bd10f2 (2027-01-02): D terminal lock
release, C manual-reclaim --reason, E worktree preflight. (The max_runtime
split-on-second-timeout behaviour is covered in test_kanban_block_classify.py.)
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_parser as kparser


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _done_card_with_lock(conn, *, expires_delta: int = -60, pid=999999,
                         lock: str | None = None) -> str:
    tid = kb.create_task(conn, title="finished", assignee="worker")
    kb.claim_task(conn, tid)
    kb.complete_task(conn, tid, summary="done")
    host = kb._host_prefix()
    claim_lock = lock or f"{host}{pid}"
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET claim_lock = ?, claim_expires = ?, worker_pid = ?, "
            "worker_started_at = 0 WHERE id = ?",
            (claim_lock, int(time.time()) + expires_delta, pid, tid))
    return tid


def test_terminal_lock_released_when_expired_same_host_pid_gone(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = _done_card_with_lock(conn)
        released, closed = kbd.release_terminal_locks(conn)
        assert released == [tid]
        row = kb.get_task(conn, tid)
        assert (row.claim_lock, row.claim_expires, row.worker_pid) == (None, None, None)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "lock_released" in kinds


def test_terminal_lock_kept_when_live_expired_or_foreign(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(kbd, "_worker_alive", lambda pid, started_at=None: True)
    with kbc.connect() as conn:
        live = _done_card_with_lock(conn, pid=4242)
        # alive pid: never released even though the card is terminal + expired
        assert kbd.release_terminal_locks(conn) == ([], [])
        assert kb.get_task(conn, live).claim_lock is not None

    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(kbd, "_worker_alive", lambda pid, started_at=None: False)
    with kbc.connect() as conn:
        not_expired = _done_card_with_lock(conn, expires_delta=+3600, pid=4243)
        foreign = _done_card_with_lock(conn, lock="otherhost:4244", pid=4244)
        # the earlier card's worker is gone now: only it is released
        assert kbd.release_terminal_locks(conn) == ([live], [])
        assert kb.get_task(conn, not_expired).claim_lock is not None
        assert kb.get_task(conn, foreign).claim_lock == "otherhost:4244"


def test_running_card_lock_is_never_touched(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="live", assignee="worker")
        kb.claim_task(conn, tid)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET claim_expires = ?, worker_pid = 999998, worker_started_at = 0 "
                "WHERE id = ?", (int(time.time()) - 60, tid))
        assert kbd.release_terminal_locks(conn) == ([], [])
        assert kb.get_task(conn, tid).claim_lock is not None


def test_terminal_card_leaked_running_run_is_closed(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = _done_card_with_lock(conn)
        run_id = conn.execute(
            "SELECT MAX(id) FROM task_runs WHERE task_id = ?", (tid,)).fetchone()[0]
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET status = 'running', outcome = NULL, "
                         "ended_at = NULL WHERE id = ?", (run_id,))
            conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (run_id, tid))
        released, closed = kbd.release_terminal_locks(conn)
        assert released == [tid] and closed == [tid]
        run = conn.execute("SELECT status, outcome, ended_at FROM task_runs WHERE id = ?",
                           (run_id,)).fetchone()
        assert run["status"] == "completed" and run["outcome"] == "completed"
        assert run["ended_at"] is not None
        assert "run_closed" in [e.kind for e in kb.list_events(conn, tid)]


def test_reclaim_cli_requires_reason(kanban_home):
    from hermes_cli import kanban as kc
    parser = kparser.build_parser(argparse.ArgumentParser().add_subparsers(dest="cmd"))
    ns = parser.parse_args(["reclaim", "t_abc123"])
    assert ns.reason is None
    assert kc._cmd_reclaim(ns) == 2          # no --reason -> refused (exit 2)
    ns = parser.parse_args(["reclaim", "t_abc123", "--reason", "operator retry"])
    assert ns.reason == "operator retry"


def test_worktree_preflight_rejects_non_repo_dir(kanban_home, tmp_path):
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="worktree preflight failed"):
            kb.create_task(conn, title="wt", assignee="worker",
                           workspace_kind="worktree", workspace_path=str(plain))


def test_worktree_preflight_accepts_git_repo(kanban_home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True, text=True)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wt ok", assignee="worker",
                             workspace_kind="worktree", workspace_path=str(repo))
        assert kb.get_task(conn, tid).workspace_kind == "worktree"


def test_worktree_preflight_allows_unmaterialised_path(kanban_home, tmp_path):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wt later", assignee="worker",
                             workspace_kind="worktree",
                             workspace_path=str(tmp_path / "repo" / ".worktrees" / "t_x"))
        assert kb.get_task(conn, tid).id == tid
