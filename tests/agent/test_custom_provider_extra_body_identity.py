"""DP-2026-101: bare ``custom`` resolves a provider's extra_body by identity, never by guessing.

Three providers share one base_url (gx10-local / gx10-router / gx10-router-review). The runtime
reports ``provider="custom"`` and keeps the user's name in ``requested_provider``; before this fix
the helper ignored that name and matched by base_url + model, so every session picked up the
review entry's ``gx10_route.task_class=final_review``.
"""

from types import SimpleNamespace

import pytest

from agent.agent_init import (
    _custom_provider_extra_body_for_agent,
    _merge_custom_provider_extra_body,
)

BASE = "http://127.0.0.1:18770/v1"


def _providers():
    return [
        {
            "provider_key": "gx10-local",
            "name": "GX10 Local",
            "base_url": BASE,
            "model": "auto-local",
            "extra_body": {"reasoning_effort": "low"},
        },
        {
            "provider_key": "gx10-router",
            "name": "GX10 Router",
            "base_url": BASE,
            "model": "auto-smart",
            "models": {"auto-fast": {}, "auto-smart": {}, "auto-heavy": {}},
        },
        {
            "provider_key": "gx10-router-review",
            "name": "GX10 Router Review",
            "base_url": BASE,
            "model": "auto-smart",
            "models": {"auto-fast": {}, "auto-smart": {}, "auto-heavy": {}},
            "extra_body": {"gx10_route": {"task_class": "final_review"}},
        },
    ]


class TestBareCustomIdentity:
    def test_bare_custom_without_identity_does_not_guess(self):
        got = _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-smart", base_url=BASE, custom_providers=_providers(),
        )
        assert got is None

    def test_requested_provider_routes_to_its_own_entry(self):
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-smart", base_url=BASE,
            custom_providers=_providers(), requested_provider="gx10-router",
        ) is None
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-smart", base_url=BASE,
            custom_providers=_providers(), requested_provider="gx10-router-review",
        ) == {"gx10_route": {"task_class": "final_review"}}

    def test_requested_provider_keeps_local_reasoning_effort(self):
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-local", base_url=BASE,
            custom_providers=_providers(), requested_provider="gx10-local",
        ) == {"reasoning_effort": "low"}

    def test_requested_provider_accepts_display_name_alias(self):
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-local", base_url=BASE,
            custom_providers=_providers(), requested_provider="GX10 Local",
        ) == {"reasoning_effort": "low"}

    def test_unknown_requested_provider_does_not_fall_back_to_siblings(self):
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-smart", base_url=BASE,
            custom_providers=_providers(), requested_provider="some-other-provider",
        ) is None

    def test_explicit_custom_slug_still_matches(self):
        assert _custom_provider_extra_body_for_agent(
            provider="custom:gx10-router-review", model="auto-smart", base_url=BASE,
            custom_providers=_providers(),
        ) == {"gx10_route": {"task_class": "final_review"}}

    def test_merge_reads_requested_provider_from_agent(self):
        agent = SimpleNamespace(
            provider="custom", model="auto-smart", base_url=BASE,
            requested_provider="gx10-router", request_overrides={},
        )
        _merge_custom_provider_extra_body(agent, _providers())
        assert agent.request_overrides == {}

    def test_bare_config_key_provider_matches_its_entry(self):
        # fallback config, /model switch and delegation pass the bare key ("gx10-local").
        assert _custom_provider_extra_body_for_agent(
            provider="gx10-local", model="auto-local", base_url=BASE, custom_providers=_providers(),
        ) == {"reasoning_effort": "low"}
        assert _custom_provider_extra_body_for_agent(
            provider="gx10-router", model="auto-smart", base_url=BASE, custom_providers=_providers(),
        ) is None

    def test_builtin_provider_name_never_matches_custom_entry(self):
        assert _custom_provider_extra_body_for_agent(
            provider="openrouter", model="auto-local", base_url=BASE, custom_providers=_providers(),
        ) is None


class TestFallbackAndSwitchRescope:
    def test_fallback_to_bare_key_gx10_local_gets_reasoning_effort(self):
        from agent.chat_completion_helpers import _rescope_fallback_extra_body

        agent = SimpleNamespace(
            provider="gx10-local", model="auto-local", base_url=BASE,
            requested_provider="gx10-local", request_overrides={},
            _custom_providers=_providers(),
        )
        _rescope_fallback_extra_body(agent, "auto-smart", "custom", BASE, "gx10-router")
        assert agent.request_overrides == {"extra_body": {"reasoning_effort": "low"}}

    def test_fallback_away_from_gx10_local_scrubs_old_extra_body(self):
        from agent.chat_completion_helpers import _rescope_fallback_extra_body

        agent = SimpleNamespace(
            provider="gx10-router", model="auto-smart", base_url=BASE,
            requested_provider="gx10-router",
            request_overrides={"extra_body": {"reasoning_effort": "low"}},
            _custom_providers=_providers(),
        )
        _rescope_fallback_extra_body(agent, "auto-local", "gx10-local", BASE, "gx10-local")
        assert "extra_body" not in agent.request_overrides

    def test_switch_provider_to_gx10_local_and_back(self):
        from agent.agent_runtime_helpers import _apply_switched_provider_request_overrides

        agent = SimpleNamespace(
            model="auto-local", base_url=BASE, requested_provider="gx10-local",
            request_overrides={"extra_body": {"stale": True}}, _custom_providers=_providers(),
        )
        _apply_switched_provider_request_overrides(agent, "gx10-local")
        assert agent.request_overrides == {"extra_body": {"reasoning_effort": "low"}}
        agent.model = "auto-smart"
        _apply_switched_provider_request_overrides(agent, "gx10-router")
        assert "extra_body" not in agent.request_overrides


class TestAmbiguityBackstop:
    def test_two_providers_only_one_with_extra_body_still_refuses(self):
        providers = [
            {"provider_key": "gx10-local", "name": "GX10 Local", "base_url": BASE,
             "model": "auto-local", "extra_body": {"reasoning_effort": "low"}},
            {"provider_key": "gx10-router-review", "name": "GX10 Router Review", "base_url": BASE,
             "model": "auto-smart", "extra_body": {"gx10_route": {"task_class": "final_review"}}},
        ]
        # The reviewer entry carries the only extra_body on the route, yet a bare custom session
        # must not be stamped final_review just because it is the only candidate.
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="auto-smart", base_url=BASE, custom_providers=providers,
        ) is None

    def test_duplicate_identity_entries_refuse(self):
        providers = [
            {"provider_key": "dup", "name": "Dup One", "base_url": BASE,
             "model": "m", "extra_body": {"a": 1}},
            {"provider_key": "dup", "name": "Dup Two", "base_url": BASE,
             "model": "m", "extra_body": {"b": 2}},
        ]
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="m", base_url=BASE,
            custom_providers=providers, requested_provider="dup",
        ) is None

    def test_single_provider_without_identity_still_works(self):
        providers = [{"name": "solo", "base_url": BASE, "model": "m", "extra_body": {"a": 1}}]
        assert _custom_provider_extra_body_for_agent(
            provider="custom", model="m", base_url=BASE, custom_providers=providers,
        ) == {"a": 1}

    def test_ambiguity_logs_warning(self, caplog):
        with caplog.at_level("WARNING", logger="run_agent"):
            got = _custom_provider_extra_body_for_agent(
                provider="custom", model="auto-smart", base_url=BASE, custom_providers=_providers(),
            )
        assert got is None
        assert any("ambiguous" in rec.message for rec in caplog.records)


class TestReviewRouteExtraBody:
    def test_load_review_credentials_cfg_carries_extra_body(self, monkeypatch):
        import hermes_cli.config as config_mod
        from agent import review_engine

        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {
            "auxiliary": {"review": {
                "provider": "gx10-router-review",
                "model": "auto-smart",
                "base_url": BASE,
                "extra_body": {"gx10_route": {"task_class": "final_review"}},
            }}
        })
        cfg = review_engine._load_review_credentials_cfg()
        assert cfg is not None
        assert cfg["request_overrides"] == {
            "extra_body": {"gx10_route": {"task_class": "final_review"}}
        }

    def test_review_extra_body_reaches_child_credentials(self):
        from agent.subagents.config import _resolve_delegation_credentials

        cfg = {
            "provider": "custom:gx10-router-review",
            "model": "auto-smart",
            "base_url": BASE,
            "api_key": "test-key",
            "api_mode": "chat_completions",
            "request_overrides": {"extra_body": {"gx10_route": {"task_class": "final_review"}}},
        }
        parent = SimpleNamespace(
            provider="custom", requested_provider="gx10-router", base_url=BASE,
            model="auto-smart", request_overrides={},
        )
        creds = _resolve_delegation_credentials(cfg, parent)
        assert creds["request_overrides"] == {
            "extra_body": {"gx10_route": {"task_class": "final_review"}}
        }

    def test_load_review_credentials_cfg_extra_body_only_inherits_credentials(self, monkeypatch):
        import hermes_cli.config as config_mod
        from agent import review_engine

        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {
            "auxiliary": {"review": {
                "extra_body": {"gx10_route": {"task_class": "final_review"}},
            }}
        })
        cfg = review_engine._load_review_credentials_cfg()
        assert cfg is not None
        assert cfg["request_overrides"] == {
            "extra_body": {"gx10_route": {"task_class": "final_review"}}
        }

    def test_load_review_credentials_cfg_without_extra_body(self, monkeypatch):
        import hermes_cli.config as config_mod
        from agent import review_engine

        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {
            "auxiliary": {"review": {
                "provider": "gx10-router-review", "model": "auto-smart", "base_url": BASE,
            }}
        })
        cfg = review_engine._load_review_credentials_cfg()
        assert cfg is not None
        assert "request_overrides" not in cfg
