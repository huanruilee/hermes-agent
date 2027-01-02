"""Per-provider ``session_affinity_compaction_epoch`` — body ``gx10_route.compaction_epoch``.

A session-aware router that pins a conversation to one upstream needs to know when the
conversation was compacted: the prefix it cached is gone, so the pin may be dropped. The epoch
is Hermes' durable committed-compaction count, sent only to a provider entry that opts in.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.chat_completion_helpers import build_api_kwargs
from agent.compaction import conversation_compression
from agent.compaction.context_compressor import ContextCompressor
from agent.opencode_affinity import COMPACTION_EPOCH_MAX, compaction_epoch
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session

_MSGS = [{"role": "user", "content": "hello"}]
_BASE = "http://127.0.0.1:18770/v1"


def _agent(session_id="sess-A", compression_count=0, request_overrides=None):
    agent = AIAgent(
        api_key="router-local", base_url=_BASE, model="auto-smart", provider="gx10-router",
        api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True,
        session_id=session_id,
    )
    agent.context_compressor = SimpleNamespace(compression_count=compression_count)
    if request_overrides is not None:
        agent.request_overrides = request_overrides
    return agent


def _providers(opted_in: bool):
    entry = {"name": "gx10-router", "provider_key": "gx10-router", "base_url": _BASE}
    if opted_in:
        entry["session_affinity_compaction_epoch"] = True
        entry["session_affinity_header"] = "X-GX10-Task-Id"
    return patch("hermes_cli.config.get_compatible_custom_providers", return_value=[entry])


def _route(kwargs):
    return (kwargs.get("extra_body") or {}).get("gx10_route") or {}


def test_epoch_starts_at_zero_and_increments_after_compaction():
    with _providers(True):
        assert _route(build_api_kwargs(_agent(compression_count=0), _MSGS))["compaction_epoch"] == 0
        assert _route(build_api_kwargs(_agent(compression_count=1), _MSGS))["compaction_epoch"] == 1
        assert _route(build_api_kwargs(_agent(compression_count=7), _MSGS))["compaction_epoch"] == 7


def test_epoch_is_clamped_to_the_router_accepted_maximum():
    assert compaction_epoch(SimpleNamespace(compression_count=COMPACTION_EPOCH_MAX + 5)) == COMPACTION_EPOCH_MAX
    assert compaction_epoch(SimpleNamespace(compression_count=-3)) == 0
    assert compaction_epoch(SimpleNamespace(compression_count=None)) == 0
    assert compaction_epoch(None) == 0


def test_epoch_deep_merges_without_clobbering_task_class():
    overrides = {"extra_body": {"gx10_route": {"task_class": "final_review"}, "service_tier": "auto"}}
    with _providers(True):
        kwargs = build_api_kwargs(_agent(compression_count=2, request_overrides=overrides), _MSGS)
    route = _route(kwargs)
    assert route["task_class"] == "final_review"
    assert route["compaction_epoch"] == 2
    assert kwargs["extra_body"]["service_tier"] == "auto"


def test_unconfigured_provider_gets_no_compaction_epoch_field():
    with _providers(False):
        kwargs = build_api_kwargs(_agent(compression_count=3), _MSGS)
    assert "gx10_route" not in (kwargs.get("extra_body") or {})
    assert "extra_body" not in kwargs


def test_session_affinity_header_still_rides_alongside_the_epoch():
    with _providers(True):
        kwargs = build_api_kwargs(_agent(session_id="sess-A", compression_count=1), _MSGS)
    assert kwargs["extra_headers"]["X-GX10-Task-Id"] == "sess-A"
    assert _route(kwargs)["compaction_epoch"] == 1


def test_config_flag_survives_provider_entry_normalization():
    """The known-keys filter must keep the opt-in; an unknown key would be dropped silently."""
    from hermes_cli.config_providers import (
        _normalize_custom_provider_entry, get_custom_provider_session_affinity_compaction_epoch,
    )

    normalized = _normalize_custom_provider_entry(
        {"name": "gx10-router", "base_url": _BASE, "session_affinity_compaction_epoch": True},
        provider_key="gx10-router")
    assert normalized["session_affinity_compaction_epoch"] is True
    assert get_custom_provider_session_affinity_compaction_epoch(_BASE, custom_providers=[normalized]) is True


def test_epoch_follows_committed_compactions_across_a_restart():
    """The epoch is the real durable committed-compaction count, not a per-process counter."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        handle = open_persistence(profile_scope(home=home))
        try:
            seed_session(handle, "s1", "cli")
            cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
            cc.bind_session_state(handle, "s1", persistence=handle)
            assert compaction_epoch(cc) == 0
            for expected in (1, 2):
                cc.compression_count += 1
                conversation_compression._persist_compression_count(cc)
                assert compaction_epoch(cc) == expected
        finally:
            handle.close()
        # A rebuilt agent binds the same row and sees the persisted epoch.
        handle = open_persistence(profile_scope(home=home))
        try:
            cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
            cc.bind_session_state(handle, "s1", persistence=handle)
            assert compaction_epoch(cc) == 2
            with _providers(True):
                agent = _agent(session_id="s1", compression_count=compaction_epoch(cc))
                assert _route(build_api_kwargs(agent, _MSGS))["compaction_epoch"] == 2
        finally:
            handle.close()
