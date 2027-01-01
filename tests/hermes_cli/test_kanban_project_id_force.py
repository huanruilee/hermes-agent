"""Every card must carry a ``project_id`` — or be refused, never silently NULL.

Gap (2027-01-01 plan-management review, item (a)): the auto-decomposed fan-out
landed four children with ``project_id IS NULL``. A project-less card is
invisible to every per-project WIP cap and admission gate, so it eats a global
slot while dodging the per-plan limits.

Covered here:

* ``create_task`` inherits the nearest ancestor's project when the caller gave
  none (the "parent has a project" path).
* A parentless card with no project either stays NULL (legacy), lands in
  ``kanban.orphan_project``, or is refused outright (``"reject"``) — the
  "no parent" path.
* The dispatcher refuses to claim a ``project_id IS NULL`` card and records a
  one-shot ``skipped_no_project`` event.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import projects_db as pdb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _make_project(name="Plan Mgmt", repo=None):
    repo = repo or f"/tmp/plan-{name.lower().replace(' ', '-')}"
    with pdb.connect_closing() as pc:
        pid = pdb.create_project(pc, name=name, folders=[repo])
        return pdb.get_project(pc, pid)


def _set_kanban_config(monkeypatch, **kanban_cfg):
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(
        cfgmod, "load_config_readonly",
        lambda *a, **k: {"kanban": dict(kanban_cfg)},
    )


# ---------------------------------------------------------------------------
# create_task: the "parent has a project" path
# ---------------------------------------------------------------------------


def test_child_card_inherits_parent_project(kanban_home, monkeypatch):
    """A child created without ``project_id`` inherits the parent's project."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    proj = _make_project()
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", project_id=proj.slug)
        assert kb.get_task(conn, parent).project_id == proj.id
        child = kb.create_task(conn, title="child", parents=[parent])
        child_task = kb.get_task(conn, child)
        event = [e for e in kb.list_events(conn, child) if e.kind == "created"][0]

    assert child_task.project_id == proj.id
    assert event.payload.get("project_id_source") == "inherited"


def test_grandchild_inherits_through_the_chain(kanban_home, monkeypatch):
    """Inheritance walks up the parent chain, not just one level."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    proj = _make_project()
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="root", project_id=proj.slug)
        mid = kb.create_task(conn, title="mid", parents=[root])
        leaf = kb.create_task(conn, title="leaf", parents=[mid])
        assert kb.get_task(conn, leaf).project_id == proj.id


def test_explicit_project_overrides_inheritance(kanban_home, monkeypatch):
    """An explicit ``project_id`` always wins over the inherited one."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    parent_proj = _make_project(name="Parent Plan")
    child_proj = _make_project(name="Child Plan")
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", project_id=parent_proj.slug)
        child = kb.create_task(conn, title="child", parents=[parent], project_id=child_proj.slug)
        assert kb.get_task(conn, child).project_id == child_proj.id


def test_inherited_project_keeps_explicit_scratch_workspace(kanban_home, monkeypatch):
    """An explicit ``scratch`` workspace stays scratch — only the project link is inherited."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    proj = _make_project()
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", project_id=proj.slug)
        child = kb.create_task(conn, title="child", parents=[parent], workspace_kind="scratch")
        task = kb.get_task(conn, child)
    assert task.project_id == proj.id
    assert task.workspace_kind == "scratch"
    assert task.workspace_path is None


# ---------------------------------------------------------------------------
# create_task: the "no parent" path
# ---------------------------------------------------------------------------


def test_parentless_card_without_project_stays_null_by_default(kanban_home, monkeypatch):
    """No parent and no project: legacy NULL (the dispatcher gate parks it)."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True, orphan_project=None)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="orphan")
        task = kb.get_task(conn, tid)
    assert task.project_id is None


def test_parentless_card_is_filed_under_orphan_project(kanban_home, monkeypatch):
    """``kanban.orphan_project`` gives parentless cards a home."""
    proj = _make_project(name="Misc")
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True, orphan_project=proj.slug)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="orphan")
        task = kb.get_task(conn, tid)
        event = [e for e in kb.list_events(conn, tid) if e.kind == "created"][0]
    assert task.project_id == proj.id
    assert event.payload.get("project_id_source") == "orphan_default"


def test_parentless_card_is_refused_when_orphan_project_rejects(kanban_home, monkeypatch):
    """``kanban.orphan_project='reject'`` fails the create closed."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True, orphan_project="reject")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="orphan_project"):
            kb.create_task(conn, title="orphan")
        assert conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE title = 'orphan'",
        ).fetchone()[0] == 0


def test_unresolvable_orphan_project_fails_closed(kanban_home, monkeypatch):
    """A configured orphan project that does not resolve is an error, not a silent NULL."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True, orphan_project="no-such-plan")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="orphan_project"):
            kb.create_task(conn, title="orphan")


# ---------------------------------------------------------------------------
# dispatcher: refuse project-less cards
# ---------------------------------------------------------------------------


def test_dispatcher_refuses_card_without_project(kanban_home, monkeypatch, all_assignees_spawnable):
    """A NULL-project card is never claimed; the board records why."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no project", assignee="alice")
        res = kbd.dispatch_once(conn, dry_run=False)
        task = kb.get_task(conn, tid)
        kinds = [e.kind for e in kb.list_events(conn, tid)]

    assert res.skipped_no_project == [tid]
    assert tid not in [s[0] for s in res.spawned]
    assert task.status == "ready", "the card must stay claimable, not be burned"
    assert "skipped_no_project" in kinds


def test_dispatcher_refusal_event_is_written_once(kanban_home, monkeypatch, all_assignees_spawnable):
    """The condition never expires on its own: one event, not one per tick."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no project", assignee="alice")
        for _ in range(3):
            kbd.dispatch_once(conn, dry_run=False)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert kinds.count("skipped_no_project") == 1


def test_dispatcher_still_claims_a_card_with_a_project(
        kanban_home, monkeypatch, all_assignees_spawnable):
    """Control: the gate is what refused the card, not the dispatcher."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=True)
    proj = _make_project()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="with project", assignee="alice", project_id=proj.slug)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert tid in [s[0] for s in res.spawned]
    assert res.skipped_no_project == []


def test_dispatcher_gate_is_off_unless_configured(
        kanban_home, monkeypatch, all_assignees_spawnable):
    """Opt-in: boards that do not use projects keep dispatching project-less cards."""
    _set_kanban_config(monkeypatch)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no project", assignee="alice")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert tid in [s[0] for s in res.spawned]
    assert res.skipped_no_project == []


def test_dispatcher_gate_can_be_switched_off(kanban_home, monkeypatch, all_assignees_spawnable):
    """``require_project_for_dispatch: false`` restores the pre-gate behaviour."""
    _set_kanban_config(monkeypatch, require_project_for_dispatch=False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no project", assignee="alice")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert tid in [s[0] for s in res.spawned]
    assert res.skipped_no_project == []
