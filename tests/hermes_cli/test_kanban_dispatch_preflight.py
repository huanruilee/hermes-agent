"""Transient/environment vs task-failure decoupling + pre-spawn preflight.

Card ``t_49c6282f`` (agy + Codex, 2027-01-01): the board's own history had five
``Kanban owner refused: ... Gateway draining: update_paused`` runs booked as
``crashed``, so a canary roll spent the cards' retry budget, and ``t_c8888585``
``gave_up`` on a worktree anchor that was not a git repo. These tests pin the
three rules that close that gap.

* transient (503 gateway_draining / channel) and environment (worktree anchor
  outside a git repo, no default workdir) are requeued WITHOUT counting a card
  failure, spaced by a backoff;
* pre-spawn preflight refuses what a worker cannot fix (anchor), what is
  already done (branch contained in ``main``) and what already spent its
  budget (``card_attempt=3/3``);
* every task-class failure posts a ``card_attempt=k/3`` comment.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_dispatch_preflight as kpf


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kb.init_db()
    return home


def _row(conn, task_id):
    return conn.execute(
        "SELECT status, consecutive_failures, last_failure_error, branch_name "
        "FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()


def _runs(conn, task_id):
    return [
        r["outcome"] for r in conn.execute(
            "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id", (task_id,)
        )
    ]


def _comments(conn, task_id):
    return [
        r["body"] for r in conn.execute(
            "SELECT body FROM task_comments WHERE task_id = ? ORDER BY id", (task_id,)
        )
    ]


def _events(conn, task_id, kind):
    return [
        r["payload"] for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
            (task_id, kind),
        )
    ]


def _git(workdir: Path, *args):
    proc = subprocess.run(
        ["git", "-C", str(workdir),
         "-c", "user.name=Test User", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True,
    )
    return proc.stdout.strip()


LOCK = kb._host_prefix() + "1"


def _repo(tmp_path):
    """A git repo on ``main`` with a task branch already merged into it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "T")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


# --------------------------------------------------------------------------
# 1. transient vs task failure — the 503 gateway_draining split
# --------------------------------------------------------------------------

def test_classify_transient_environment_and_task():
    assert kpf.classify_error(
        "pid 1 exited with code 1 Worker's last output: 'Kanban owner refused: "
        "Kanban owner silent for 181s: Gateway draining: update_paused'"
    ) == kpf.TRANSIENT
    assert kpf.classify_error("503 gateway_draining while the canary rolls") == kpf.TRANSIENT
    assert kpf.classify_error(
        "workspace: task t_x worktree path '/home/h/.worktrees/t_x' is not inside a git repo"
    ) == kpf.ENVIRONMENT
    assert kpf.classify_error("IndexError: list index out of range") == kpf.TASK
    assert kpf.is_infrastructure_error("connection reset by peer") is True
    assert kpf.is_infrastructure_error("assertion failed in the card's own code") is False


def test_transient_backoff_doubles_and_is_capped(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TRANSIENT_BACKOFF_SECONDS", "60")
    assert kpf.transient_backoff_seconds(1) == 60
    assert kpf.transient_backoff_seconds(2) == 120
    assert kpf.transient_backoff_seconds(3) == 240
    assert kpf.transient_backoff_seconds(50) == kpf.MAX_TRANSIENT_BACKOFF_SECONDS
    assert kpf.transient_backoff_seconds(0) == 60


def test_transient_death_is_not_a_card_failure(kanban_home, monkeypatch):
    """``503 gateway_draining``: requeued, attempt count unchanged.

    ``detect_crashed_workers`` books the death; then a later real run completes
    and the card's attempt counter never moved — that is the DoD assertion.
    """
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="transient", assignee="alice")
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, int(__import__("time").time()))
            conn.execute(
                "UPDATE tasks SET status='running', worker_pid=?, claim_lock=?, worker_started_at=? WHERE id=?",
                (999001, LOCK, "unfingerprinted", tid),
            )
        monkeypatch.setattr(kbd, "_worker_alive", lambda pid, fingerprint=None: False)
        monkeypatch.setattr(
            kbd, "_worker_final_output",
            lambda task_id, board=None: (
                "Kanban owner refused: Kanban owner silent for 181s: Gateway draining: update_paused"
            ),
        )
        classified = kbd._classify_dead_worker(999001, LOCK, 1, task_id=tid, board=None)
        assert classified.transient is True, "drain wording must classify transient"
        assert classified.run_outcome == "transient"
        assert classified.event_kind == "transient"

        kbd.detect_crashed_workers(conn)
        row = _row(conn, tid)
        assert row["consecutive_failures"] == 0
        assert row["status"] in ("ready", "review")
        assert _runs(conn, tid) == ["transient"]
        assert kpf.card_attempts(conn, tid) == 0
        assert _comments(conn, tid) == []

        # And the retry after the drain completes with the counter still clean.
        kb.complete_task(conn, tid, summary="done")
        assert _row(conn, tid)["status"] == "done"
        assert kpf.card_attempts(conn, tid) == 0
    finally:
        conn.close()


def test_transient_death_releases_to_ready_without_breaker(kanban_home, monkeypatch):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="transient-breaker", assignee="alice")
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 1)
            conn.execute(
                "UPDATE tasks SET status='running', worker_pid=?, claim_lock=?, worker_started_at=?, "
                "started_at=? WHERE id=?", (999002, LOCK, "fp", 1, tid),
            )
        monkeypatch.setattr(kbd, "_worker_alive", lambda pid, fingerprint=None: False)
        monkeypatch.setattr(kbd, "_worker_final_output", lambda task_id, board=None: "")
        monkeypatch.setattr(
            kbd, "_classify_dead_worker",
            lambda pid, claimer, code, **kw: kbd._DeadWorker(
                "nonzero_exit", 1,
                "pid exited with code 1: 503 gateway_draining",
                "crashed", {"pid": pid}, transient=True,
            ),
        )
        sweep = kbd._reclaim_dead_workers(conn)
        assert sweep.transient == [tid]
        assert sweep.crash_details == []
        row = _row(conn, tid)
        assert row["status"] == "ready"
        assert row["consecutive_failures"] == 0
    finally:
        conn.close()


def test_task_class_crash_still_counts(kanban_home, monkeypatch):
    """The counter is not simply turned off: a real crash still spends budget."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="crash", assignee="alice")
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 1)
            conn.execute(
                "UPDATE tasks SET status='running', worker_pid=?, claim_lock=?, worker_started_at=? WHERE id=?",
                (999003, LOCK, "fp", tid),
            )
        monkeypatch.setattr(kbd, "_worker_alive", lambda pid, fingerprint=None: False)
        kbd.detect_crashed_workers(conn)
        assert _row(conn, tid)["consecutive_failures"] == 1
        assert kpf.card_attempts(conn, tid) == 1
        assert _comments(conn, tid) == ["card_attempt=1/3"]
    finally:
        conn.close()


# --------------------------------------------------------------------------
# 2. preflight: worktree anchor, already merged, attempts exhausted
# --------------------------------------------------------------------------

def test_worktree_anchor_not_a_git_repo_is_an_environment_error(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="anchor", assignee="alice", workspace_kind="worktree")
        verdict = kpf.preflight(conn, kb.get_task(conn, tid), str(tmp_path_of(conn, tid) / "nope"))
        assert verdict.action == "env_error"
        assert "not inside a git repo" in verdict.reason
        assert verdict.detail["preflight"] == "worktree_anchor"
    finally:
        conn.close()


def tmp_path_of(conn, task_id):
    row = conn.execute("SELECT workspace_path FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return Path(row["workspace_path"] or "/nonexistent")


def test_preflight_env_error_does_not_spend_budget(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="anchor-infra", assignee="alice", workspace_kind="worktree")
        assert kpf.card_attempts(conn, tid) == 0
        # The dispatcher records this as infrastructure: retryable, never tripped.
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 1)
        kbd._record_task_failure(
            conn, tid, "workspace: not inside a git repo", outcome="spawn_failed",
            release_claim=True, end_run=True, infrastructure=True,
        )
        assert _row(conn, tid)["consecutive_failures"] == 0
        assert _row(conn, tid)["status"] == "ready"
        assert kpf.card_attempts(conn, tid) == 0
        assert _comments(conn, tid) == []
    finally:
        conn.close()


# The live-system guard trips on any subprocess here because this repo is being
# run from a worktree under the real HERMES_HOME (its launcher-name lookup reads
# <worktree>/manifest.json). Every git call below is confined to tmp_path.
@pytest.mark.live_system_guard_bypass
def test_preflight_already_merged_to_main(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        repo = _repo(tmp_path)
        _git(repo, "checkout", "-qb", "fix/merged")
        (repo / "g.txt").write_text("y")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "work")
        _git(repo, "checkout", "-q", "main")
        _git(repo, "merge", "-q", "--ff-only", "fix/merged")

        tid = kb.create_task(conn, title="merged", assignee="alice")
        with kb.write_txn(conn):
            kb._kbws_set_branch(conn, tid, "fix/merged") if hasattr(kb, "_kbws_set_branch") else None
        branch = "fix/merged"
        verdict = kpf.preflight(conn, _TaskLike(tid, workspace_kind="scratch", branch_name=branch), str(repo))
        assert verdict.action == "already_merged"
        assert verdict.detail["branch"] == "fix/merged"
        assert verdict.detail["sha"] == _git(repo, "rev-parse", "fix/merged")

        # An unmerged branch keeps the card running.
        _git(repo, "checkout", "-qb", "fix/open")
        (repo / "h.txt").write_text("z")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "open work")
        verdict2 = kpf.preflight(conn, _TaskLike(tid, workspace_kind="scratch", branch_name="fix/open"), str(repo))
        assert verdict2.action == "proceed"
    finally:
        conn.close()


def test_preflight_attempts_exhausted_hands_to_a_human(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="exhausted", assignee="alice")
        for i in range(kpf.CARD_ATTEMPT_LIMIT):
            with kb.write_txn(conn):
                kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 100 + i)
            kbd._record_task_failure(
                conn, tid, f"boom {i}", outcome="spawn_failed",
                failure_limit=99, release_claim=True, end_run=True,
            )
        assert kpf.card_attempts(conn, tid) == kpf.CARD_ATTEMPT_LIMIT
        verdict = kpf.preflight(conn, kb.get_task(conn, tid), None)
        assert verdict.action == "attempts_exhausted"
        assert verdict.detail["card_attempt"] == 3
        assert "card_attempt=3/3" in verdict.reason

        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 200)
        verdict2 = kpf.preflight(conn, kb.get_task(conn, tid), None)
        assert verdict2.action == "attempts_exhausted"
    finally:
        conn.close()


def test_preflight_budget_resets_after_success(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="reset", assignee="alice")
        for i in range(3):
            with kb.write_txn(conn):
                kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 300 + i)
            kbd._record_task_failure(conn, tid, f"boom {i}", outcome="spawn_failed",
                                     failure_limit=99, release_claim=True, end_run=True)
        assert kpf.card_attempts(conn, tid) == 3
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 400)
        kb.complete_task(conn, tid, summary="done")
        assert kpf.card_attempts(conn, tid) == 0
        assert kpf.preflight(conn, kb.get_task(conn, tid), None).action == "proceed"
    finally:
        conn.close()


def test_transient_and_infra_runs_never_spend_budget(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="mix", assignee="alice")
        with kb.write_txn(conn):
            kb._claim_and_open_run(conn, tid, "ready", LOCK, 0, 500)
            conn.execute(
                "INSERT INTO task_runs (task_id, status, outcome, metadata, started_at, ended_at) "
                "VALUES (?,?,?,?,?,?)",
                (tid, "transient", "transient", '{"transient": true}', 1, 1),
            )
            conn.execute(
                "INSERT INTO task_runs (task_id, status, outcome, metadata, started_at, ended_at) "
                "VALUES (?,?,?,?,?,?)",
                (tid, "spawn_failed", "spawn_failed", '{"infrastructure": true}', 1, 1),
            )
            conn.execute(
                "INSERT INTO task_runs (task_id, status, outcome, metadata, started_at, ended_at) "
                "VALUES (?,?,?,?,?,?)", (tid, "crashed", "crashed", None, 1, 1),
            )
        assert kpf.card_attempts(conn, tid) == 1
        assert _comments(conn, tid) == []
    finally:
        conn.close()


class _TaskLike:
    """Minimal stand-in for ``kb.Task`` for the pure preflight helpers."""

    def __init__(self, task_id, workspace_kind="scratch", branch_name=None):
        self.id = task_id
        self.workspace_kind = workspace_kind
        self.branch_name = branch_name
        self.current_run_id = None


def test_record_attempt_comment_body():
    assert kpf.attempt_note(2) == "card_attempt=2/3"
    assert kpf.attempt_note(1, limit=5) == "card_attempt=1/5"
