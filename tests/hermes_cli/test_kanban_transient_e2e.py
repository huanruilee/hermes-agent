"""Real end-to-end (no dispatcher mocks) for the transient / preflight fix.

Card ``t_3dfa3855`` (R22 follow-up of ``t_49c6282f``). ``test_kanban_dispatch_preflight.py``
pins the rules with the worker boundary monkeypatched (``kb._pid_alive``, fake pids);
these two tests do not. They run the real ``dispatch_once`` tick against a real kanban DB,
spawn real worker subprocesses whose stdout/stderr goes to the real per-task worker log,
read real /proc liveness and the real exit trailer, and wait out the real backoff.

DoD 1 — a worker dies on the canary-roll wording the 2027-01-01 00:53 incident recorded
(``Kanban owner refused: Kanban owner silent for 192s: Gateway draining: not_ready``):
the run is booked ``transient``, the card is requeued with ``consecutive_failures``
untouched and no ``card_attempt`` comment, ``check_respawn_guard`` holds it for the 60s
transient backoff, and after the backoff the re-dispatch's worker completes the card —
``card_attempts`` stays 0.

DoD 2 — a drain hard-kill (SIGKILL mid-run, the ``t_4e3874c7`` 05:25 EOFError shape) is
picked up by the real crash sweep, the orphan is reclaimed, and the card is re-dispatched
exactly once to a worker that completes it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_dispatch_preflight as kpf
from hermes_cli.kanban_worker_log import record_spawn_log_offset

REPO_ROOT = Path(__file__).resolve().parents[2]

# These tests spawn and reap their own stub worker children (python running a tmp script);
# the marker lets the live-system guard skip its gateway-intent probe, which itself reads
# the repo payload manifest (refused when the checkout is a worktree under the real home).
pytestmark = [pytest.mark.spawns_gateway_lookalike]

# Verbatim wording from the 2027-01-01 00:53 canary incident (t_f8b5f84d crashed event).
CANARY_503 = "Kanban owner refused: Kanban owner silent for 192s: Gateway draining: not_ready"

WORKER = r'''
import os, sys, time
sys.path.insert(0, os.environ["E2E_REPO_ROOT"])
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

mode, task_id = sys.argv[1], sys.argv[2]
if mode == "drain503":
    print(os.environ["E2E_503_TEXT"], flush=True)
    print("[kanban-worker-exit] rc=1", flush=True)
    sys.exit(1)
if mode == "hang":
    print("worker started; waiting for the drain hard-kill", flush=True)
    time.sleep(600)
    sys.exit(0)
if mode == "complete":
    conn = kbc.connect()
    row = kb.get_task(conn, task_id)
    ok = kb.complete_task(
        conn, task_id, summary="e2e worker completed",
        expected_run_id=row.current_run_id,
    )
    print(f"completed={ok}", flush=True)
    print("[kanban-worker-exit] rc=0", flush=True)
    sys.exit(0)
sys.exit(2)
'''


@pytest.fixture
def e2e(tmp_path, monkeypatch, all_assignees_spawnable):
    """Real HERMES_HOME, real DB, real worker subprocesses (no pid mocks)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    script = tmp_path / "worker_e2e.py"
    script.write_text(WORKER, encoding="utf-8")
    conn = kbc.connect()
    state = types.SimpleNamespace(conn=conn, plan={}, procs=[], script=script)

    def spawn(task, workspace, board=None):
        plan = state.plan.get(task.id) or []
        mode = plan.pop(0) if plan else "complete"
        log_f = kbd._open_worker_log(task, board)
        record_spawn_log_offset(task.id, board, os.fstat(log_f.fileno()).st_size)
        env = dict(os.environ, E2E_REPO_ROOT=str(REPO_ROOT), E2E_503_TEXT=CANARY_503)
        proc = subprocess.Popen(
            [sys.executable, str(state.script), mode, task.id],
            cwd=workspace, stdout=log_f, stderr=subprocess.STDOUT, env=env,
        )
        log_f.close()
        state.procs.append(proc)
        return proc.pid

    state.spawn = spawn
    yield state
    for proc in state.procs:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    conn.close()


def _runs(conn, task_id):
    return [r["outcome"] for r in conn.execute(
        "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id", (task_id,))]


def _comments(conn, task_id):
    return [r["body"] for r in conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? ORDER BY id", (task_id,))]


def test_real_503_draining_backoff_then_completed_e2e(e2e):
    """503 gateway_draining → transient booking → real 60s backoff → re-dispatch → completed."""
    conn = e2e.conn
    tid = kb.create_task(conn, title="transient 503 e2e", assignee="alice")
    e2e.plan[tid] = ["drain503", "complete"]

    # Tick 1: claim the card and spawn the real worker that dies on the canary wording.
    r1 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert [t[0] for t in r1.spawned] == [tid], r1
    w1 = e2e.procs[-1]
    assert w1.wait(timeout=30) == 1
    assert "Gateway draining" in kb.read_worker_log(tid)

    # Tick 2: the crash sweep reads the real exit trailer + worker output from the log.
    r2 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert r2.transient == [tid]
    assert r2.spawned == []  # held by the transient backoff — NOT re-spawned
    row = conn.execute(
        "SELECT status, consecutive_failures, last_failure_error FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["status"] == "ready"
    assert row["consecutive_failures"] == 0
    assert "Gateway draining" in row["last_failure_error"]
    assert _runs(conn, tid) == ["transient"]
    assert kpf.card_attempts(conn, tid) == 0
    assert not any("card_attempt" in body for body in _comments(conn, tid))
    assert kbd.check_respawn_guard(conn, tid) == "transient_cooldown"
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'transient'", (tid,)
    ).fetchall()
    assert ev and json.loads(ev[0]["payload"]).get("transient") is True

    # The real backoff: transient_backoff_seconds(1) = 60s, measured from the run's ended_at.
    hold = kpf.transient_backoff_seconds(1)
    assert hold == 60
    ended_at = kb._to_epoch(conn.execute(
        "SELECT ended_at FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()[0])
    time.sleep(max(0.0, hold - (time.time() - ended_at)) + 1.0)  # health: allow HX013 -- the 60s transient backoff is the behaviour under test
    assert kbd.check_respawn_guard(conn, tid) is None

    # Tick 3: after the backoff the card is re-dispatched; the worker completes it.
    r3 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert [t[0] for t in r3.spawned] == [tid]
    w2 = e2e.procs[-1]
    assert w2.wait(timeout=30) == 0

    row = conn.execute(
        "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert (row["status"], row["consecutive_failures"]) == ("done", 0)
    assert _runs(conn, tid) == ["transient", "completed"]
    assert kpf.card_attempts(conn, tid) == 0
    assert not any("card_attempt" in body for body in _comments(conn, tid))
    assert len(e2e.procs) == 2


def test_real_drain_hard_kill_reclaim_and_idempotent_redispatch_e2e(e2e):
    """Drain hard-kill mid-run → orphan reclaim → exactly one re-dispatch → completed."""
    conn = e2e.conn
    tid = kb.create_task(conn, title="drain hard kill e2e", assignee="alice")
    e2e.plan[tid] = ["hang", "complete"]

    r1 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert [t[0] for t in r1.spawned] == [tid], r1
    w1 = e2e.procs[-1]
    deadline = time.time() + 30
    while time.time() < deadline and "worker started" not in kb.read_worker_log(tid):
        time.sleep(0.1)
    assert "worker started" in kb.read_worker_log(tid)
    assert conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()[0] == "running"

    # The drain hard-kills the worker mid-run (SIGKILL: no exit trailer, no result).
    w1.kill()
    w1.wait(timeout=10)

    # Tick 2 (spawn budget 0): the real crash sweep reclaims the dead orphan.
    r2 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3, max_spawn=0)
    assert r2.crashed == [tid]
    assert r2.spawned == []
    row = conn.execute(
        "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["status"] == "ready"
    # A hard-kill without the drain wording is a task-class crash: it DOES spend budget.
    assert row["consecutive_failures"] == 1
    assert any("card_attempt=1/3" in body for body in _comments(conn, tid))
    assert _runs(conn, tid) == ["crashed"]

    # Tick 2b: the sweep is idempotent — nothing left to reclaim, still one run booked.
    r2b = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3, max_spawn=0)
    assert r2b.crashed == []
    assert r2b.spawned == []
    assert _runs(conn, tid) == ["crashed"]

    # Tick 3: the card is re-dispatched exactly once; that worker completes it.
    r3 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert [t[0] for t in r3.spawned] == [tid]
    w2 = e2e.procs[-1]
    assert w2.pid != w1.pid
    assert w2.wait(timeout=30) == 0

    # Tick 4: nothing left to do — one claim at a time, no double booking.
    r4 = kbd.dispatch_once(conn, spawn_fn=e2e.spawn, failure_limit=3)
    assert r4.spawned == []
    assert r4.crashed == []
    row = conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["status"] == "done"
    assert _runs(conn, tid) == ["crashed", "completed"]
    assert len(e2e.procs) == 2
