"""Dispatcher preflight: transient/environment vs task-failure decoupling.

Two independent questions, answered before a card is ever spawned and again when
a worker dies:

1. **Who is at fault?** A transient gateway/channel condition (``503
   gateway_draining`` while a canary rolls, a reset channel, a refused owner)
   and an environment precondition (a worktree anchor that is not a git repo, a
   board with no default workdir) say nothing about the CARD. Booking them as
   task failures spends the card's retry budget on the infrastructure: a card
   dies ``gave_up`` for a reason a retry a minute later would not have hit.
   Only a task-class failure counts toward the card's continuation budget.

2. **Is there anything left to do?** A card whose branch is already merged into
   ``main`` must NOT re-run the implementation; the dispatcher closes it as a
   verification pass instead. A card that already spent its whole continuation
   budget (``card_attempt=3/3``) goes to a human, not to a fourth worker.

Nothing here writes to the board: every function is a pure read (git, the
kanban DB) returning a verdict the dispatcher acts on.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field
from typing import Any, Optional

# A card may be re-dispatched at most this many times on TASK-class failures.
# Reaching the cap hands the card to a human instead of burning a fourth worker.
CARD_ATTEMPT_LIMIT = 3

# Gateway / channel conditions that say nothing about the card. Kept to
# unmistakable gateway wording: the text judged includes the worker's own last
# output, and a bare "503" or "service unavailable" there can be benign context.
_TRANSIENT_RE = re.compile(
    r"gateway_draining|gateway draining|gateway_unavailable|gateway unavailable|"
    r"update_paused|kanban owner refused|kanban owner silent|"
    r"connection reset by peer|channel closed|channel unavailable",
    re.IGNORECASE,
)

# Environment preconditions: the host could not place the worker, so the card
# never ran. Same booking as a transient condition (no budget spent).
_ENVIRONMENT_RE = re.compile(
    r"not inside a git repo|does not point at a git repo root|"
    r"has no default_workdir|has workspace_kind=worktree but no workspace_path|"
    r"restart-safe scope|profile config unavailable",
    re.IGNORECASE,
)

TRANSIENT = "transient"
ENVIRONMENT = "environment"
TASK = "task"

# Backoff before a transient failure is retried: base * 2^(streak-1), capped.
DEFAULT_TRANSIENT_BACKOFF_SECONDS = 60
MAX_TRANSIENT_BACKOFF_SECONDS = 900


def classify_error(text: Any) -> str:
    """``transient`` | ``environment`` | ``task`` for one error string.

    Transient first (a 503 during a canary roll is the common case), then
    environment preconditions, else the card itself is at fault.
    """
    s = str(text or "")
    if not s:
        return TASK
    if _TRANSIENT_RE.search(s):
        return TRANSIENT
    if _ENVIRONMENT_RE.search(s):
        return ENVIRONMENT
    return TASK


def is_infrastructure_error(text: Any) -> bool:
    """True when the failure must NOT spend the card's continuation budget."""
    return classify_error(text) in (TRANSIENT, ENVIRONMENT)


def transient_backoff_seconds(streak: int, *, base: Optional[int] = None) -> int:
    """Seconds to wait before retrying after ``streak`` consecutive transient
    failures: exponential from ``base`` (default 60s), capped at 15 minutes.

    ``base`` is a parameter, not an environment variable: behavioural settings
    live in config.yaml, not in a new ``HERMES_*`` variable (HX002)."""
    base_s = int(base or 0)
    if base_s <= 0:
        base_s = DEFAULT_TRANSIENT_BACKOFF_SECONDS
    n = max(1, int(streak or 1))
    return int(min(base_s * (2 ** (n - 1)), MAX_TRANSIENT_BACKOFF_SECONDS))


def mark_transient_dead_worker(dead: Any, pid: int) -> bool:
    """Re-classify an already-classified dead worker as ``transient``.

    Runs AFTER the worker's own last words were folded into ``dead.error_text``:
    a gateway drain shows up as ``Kanban owner refused: ... Gateway draining:
    update_paused`` in the output, not in the exit code (rc=1). Booking that as a
    crash spends the card's budget on a canary roll. Returns True when flipped.
    """
    if dead.rate_limited or dead.protocol_violation or dead.terminal_provider or dead.transient:
        return False
    if classify_error(dead.error_text) != TRANSIENT:
        return False
    dead.transient = True
    dead.event_kind = "transient"
    dead.event_payload["transient"] = True
    dead.error_text = (
        f"pid {pid} died on a transient gateway/channel condition "
        f"(not a card failure): {dead.error_text}"
    )
    return True


# --------------------------------------------------------------------------
# card_attempt=k/N — the card's continuation budget
# --------------------------------------------------------------------------

def _run_metadata(raw: Any) -> dict:
    try:
        meta = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def card_attempts(conn: sqlite3.Connection, task_id: str) -> int:
    """Task-class failure attempts booked against this card since its last success.

    Counted from ``task_runs`` (durable across ``unblock``, which resets
    ``consecutive_failures``): a run whose outcome is a failure and whose
    metadata is NOT marked ``infrastructure`` (transient / environment) — those
    never spend the budget, so the count stays put across a gateway roll. A
    successful run resets the budget, mirroring ``consecutive_failures``.
    """
    rows = conn.execute(
        "SELECT id, outcome, metadata FROM task_runs WHERE task_id = ? ORDER BY id",
        (task_id,),
    ).fetchall()
    count = 0
    for row in rows:
        outcome = row["outcome"] if isinstance(row, sqlite3.Row) else row[1]
        raw_meta = row["metadata"] if isinstance(row, sqlite3.Row) else row[2]
        if outcome in ("completed", "done", "review_requested"):
            count = 0
            continue
        if outcome not in ("crashed", "spawn_failed", "timed_out", "gave_up"):
            continue
        meta = _run_metadata(raw_meta)
        if meta.get("infrastructure") or meta.get("transient"):
            continue
        count += 1
    return count


def attempt_note(k: int, limit: int = CARD_ATTEMPT_LIMIT) -> str:
    """The card comment body: ``card_attempt=k/3``."""
    return f"card_attempt={int(k)}/{int(limit)}"


def record_attempt_comment(
    conn: sqlite3.Connection, task_id: str, k: int, *, limit: int = CARD_ATTEMPT_LIMIT,
) -> None:
    """Post the ``card_attempt=k/3`` comment on the card (best-effort)."""
    from hermes_cli import kanban_db as _kb

    try:
        _kb.add_comment(conn, task_id, "dispatcher", attempt_note(k, limit))
    except Exception:  # health: allow BLE001 -- bookkeeping must never break a dispatch tick; the traceback is logged
        _kb._log.warning("kanban dispatcher: attempt comment failed for %s", task_id, exc_info=True)


# --------------------------------------------------------------------------
# Pre-spawn preflight
# --------------------------------------------------------------------------

@dataclass
class PreflightVerdict:
    """What the dispatcher should do with a claimed card before spawning."""

    action: str = "proceed"          # proceed | env_error | already_merged | attempts_exhausted
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


def _git(path: str, *args: str, timeout: int = 15) -> Optional[subprocess.CompletedProcess]:
    """``git -C path args`` through the workspace's guarded git; None when unavailable.

    Reuses :func:`kanban_db_workspace._git`, which resolves an absolute git and
    the non-interactive repo env — the dispatcher runs git unattended, so a bare
    ``git`` with the user's env would honour ``core.fsmonitor`` and hooks.
    """
    try:
        from pathlib import Path

        from hermes_cli.kanban_db_workspace import _git as _ws_git

        return _ws_git(Path(str(path)), *args, timeout=timeout)
    except Exception:  # health: allow BLE001 -- any git probe failure means "cannot verify"; the caller reads None that way
        return None


def worktree_anchor_error(workspace_path: Optional[str]) -> Optional[str]:
    """Error text when ``workspace_path`` is not a usable git anchor, else None.

    The ``t_c8888585`` failure: a worktree anchor outside any git repo. Nothing
    about the card ran, so this is an environment precondition, not a failure.
    """
    if not workspace_path:
        return "worktree anchor: no workspace_path resolved"
    probe = _git(str(workspace_path), "rev-parse", "--is-inside-work-tree")
    if probe is None:
        return f"worktree anchor: git unavailable for {workspace_path}"
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return (
            f"worktree anchor: '{workspace_path}' is not inside a git repo "
            "and does not point at a git repo root"
        )
    return None


def _branch_merged_sha(workspace_path: str, branch: str, base: str = "main") -> Optional[str]:
    """``sha`` when ``branch`` is already contained in ``base``, else None.

    ``git merge-base --is-ancestor <branch> <base>`` answers exactly "does base
    already contain everything on branch" — the P0-3 case (the commit was merged
    into main but the card re-ran anyway).
    """
    branch = (branch or "").strip()
    if not branch or branch in (base, "HEAD"):
        return None
    tip = _git(str(workspace_path), "rev-parse", "--verify", "--quiet", f"{branch}^{{commit}}")
    if tip is None or tip.returncode != 0 or not tip.stdout.strip():
        return None
    base_rev = _git(str(workspace_path), "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    if base_rev is None or base_rev.returncode != 0 or not base_rev.stdout.strip():
        return None
    anc = _git(str(workspace_path), "merge-base", "--is-ancestor", branch, base)
    if anc is None or anc.returncode != 0:
        return None
    return tip.stdout.strip()


def preflight(
    conn: sqlite3.Connection,
    task: Any,
    workspace: Optional[str] = None,
    *,
    base_branch: str = "main",
    attempt_limit: int = CARD_ATTEMPT_LIMIT,
) -> PreflightVerdict:
    """Decide, before spawning, whether this card should run at all.

    Order: continuation budget (cheapest, DB-only) -> worktree anchor (an
    environment precondition the card cannot fix) -> already merged into main
    (nothing left to implement, close as verification).
    """
    task_id = getattr(task, "id", None) or (task["id"] if isinstance(task, dict) else None)
    if not task_id:
        return PreflightVerdict()
    attempts = card_attempts(conn, task_id)
    if attempts >= attempt_limit:
        return PreflightVerdict(
            "attempts_exhausted",
            f"{attempt_note(attempts, attempt_limit)} — continuation budget spent; hand to a human",
            {"card_attempt": attempts, "card_attempt_limit": attempt_limit},
        )
    kind = getattr(task, "workspace_kind", None)
    if kind is None and isinstance(task, dict):
        kind = task.get("workspace_kind")
    if kind == "worktree":
        anchor_error = worktree_anchor_error(workspace)
        if anchor_error:
            return PreflightVerdict("env_error", anchor_error, {"preflight": "worktree_anchor"})
    branch = getattr(task, "branch_name", None)
    if branch is None and isinstance(task, dict):
        branch = task.get("branch_name")
    if workspace and branch:
        merged_sha = _branch_merged_sha(str(workspace), str(branch), base=base_branch)
        if merged_sha:
            return PreflightVerdict(
                "already_merged",
                f"branch '{branch}' is already contained in {base_branch} ({merged_sha[:12]}); "
                "close as verification instead of re-running",
                {"branch": branch, "base": base_branch, "sha": merged_sha},
            )
    return PreflightVerdict()


def handle_preflight(
    conn: sqlite3.Connection,
    task: Any,
    workspace: Optional[str],
    *,
    result: Any,
    failure_limit: int,
    record_failure: Any,
) -> bool:
    """Act on the pre-spawn verdict. True when the card was handled (do NOT spawn).

    Lives here (not in the dispatcher) so the dispatch module's size and branch
    count stay put; ``record_failure`` is the dispatcher's ``_record_task_failure``.
    """
    verdict = preflight(conn, task, workspace)
    if verdict.action == "proceed":
        return False
    from hermes_cli import kanban_db as _kb

    tid = task.id
    if verdict.action == "env_error":
        if record_failure(
            conn, tid, f"preflight: {verdict.reason}", outcome="spawn_failed",
            failure_limit=failure_limit, release_claim=True, end_run=True,
            infrastructure=True, event_payload_extra={"preflight": "worktree_anchor"},
        ):
            result.auto_blocked.append(tid)
        result.preflight_env_error.append((tid, verdict.reason))
        return True
    if verdict.action == "attempts_exhausted":
        k = int(verdict.detail.get("card_attempt") or CARD_ATTEMPT_LIMIT)
        record_attempt_comment(conn, tid, k)
        blocked = _kb.block_task(
            conn, tid, reason=verdict.reason, kind="needs_input",
            expected_run_id=task.current_run_id,
        )
        if not blocked:
            record_failure(
                conn, tid, verdict.reason, outcome="spawn_failed", failure_limit=failure_limit,
                release_claim=True, end_run=True, force_trip=True,
                event_payload_extra={"card_attempt": k, "preflight": "attempts_exhausted"},
            )
            result.auto_blocked.append(tid)
        result.preflight_attempts_exhausted.append(tid)
        return True
    if verdict.action == "already_merged":
        _kb.add_comment(conn, tid, "dispatcher", f"preflight: {verdict.reason}")
        _kb.request_review(
            conn, tid, summary=f"preflight: {verdict.reason}",
            metadata={"preflight": "already_merged", **verdict.detail},
            expected_run_id=task.current_run_id,
        )
        result.preflight_already_merged.append(tid)
        return True
    return False
