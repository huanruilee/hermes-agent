"""Identity-scoped resolution of a custom provider entry's ``extra_body``.

Runtime providers canonicalize named custom endpoints to ``provider="custom"`` and keep the
user's name in ``requested_provider``; fallback and /model switch can pass the bare config key.
This module resolves the destination entry by identity (never by base_url guessing) and layers
its ``extra_body`` onto the request; re-exported from ``agent.agent_init`` for existing callers.
"""

import logging
from typing import Any, Optional

logger = logging.getLogger("run_agent")


def _normalized_custom_base_url(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().rstrip("/")


def _custom_provider_model_matches(agent_model: str, entry: dict[str, Any]) -> bool:
    agent_model_norm = str(agent_model or "").strip().lower()
    # Multi-model entries (`providers.<name>.models` mapping / legacy `models:` list):
    # matching ANY catalog entry counts, else a provider whose `model` differs from the
    # session model drops its extra_body (e.g. OpenAI service_tier) → wrong billing tier.
    models = entry.get("models")
    catalog = [str(m).strip().lower() for m in models] if isinstance(models, (dict, list, tuple)) else []
    if catalog and agent_model_norm in catalog:
        return True
    provider_model = str(entry.get("model", "") or "").strip().lower()
    return (not provider_model and not catalog) or provider_model == agent_model_norm


def _custom_provider_entry_aliases(entry: dict[str, Any]) -> set[str]:
    """Lowercase identity aliases for one custom-provider entry (name / provider_key / ``custom:<slug>``)."""
    name = str(entry.get("name", "") or "").strip()
    provider_key = str(entry.get("provider_key", "") or "").strip()
    try:
        from hermes_cli.providers import custom_provider_aliases
        return set(custom_provider_aliases(name, provider_key))
    except Exception:  # health: allow BLE001 -- identity matching must not crash agent init
        logger.debug("custom provider alias lookup failed for %r", name, exc_info=True)
        aliases = {v.strip().lower() for v in (name, provider_key) if v and v.strip()}
        return aliases | {f"custom:{a}" for a in aliases if not a.startswith("custom:")}


def _custom_provider_extra_body_for_agent(
    *, provider: str, model: str, base_url: str, custom_providers: list[dict[str, Any]],
    requested_provider: str = "",
) -> Optional[dict[str, Any]]:
    """Layer the destination custom provider entry's ``extra_body`` onto a request.

    Runtime providers canonicalize every named custom endpoint to ``provider="custom"`` and keep the
    user's name in ``requested_provider`` (CLI, gateway and TUI all pass it); a ``custom:<slug>``
    provider already carries its identity in the provider string. When neither names an entry on the
    route, do NOT guess between siblings sharing one base_url: an ambiguous route resolves to None.
    """
    provider_norm = (provider or "").strip().lower()
    if not provider_norm:
        return None
    if provider_norm == "custom" or provider_norm.startswith("custom:"):
        provider_key_filter = provider_norm.partition(":")[2].strip()
        if not provider_key_filter:
            requested_norm = (requested_provider or "").strip().lower()
            if requested_norm and requested_norm not in {"custom", "auto"}:
                provider_key_filter = requested_norm
    else:
        # fallback config, /model switch and delegation can hand us the bare custom config key
        # (``gx10-local``) instead of ``custom:gx10-local`` -- it is a filter, and must match an
        # entry alias on this route (built-in provider names simply match nothing -> None).
        provider_key_filter = provider_norm
    target_url = _normalized_custom_base_url(base_url)
    if not target_url:
        return None

    route_entries = [
        entry for entry in (custom_providers or [])
        if isinstance(entry, dict) and _normalized_custom_base_url(entry.get("base_url")) == target_url
    ]
    if provider_key_filter:
        route_entries = [e for e in route_entries if provider_key_filter in _custom_provider_entry_aliases(e)]
    if not route_entries:
        return None
    if len(route_entries) > 1:
        logger.warning(
            "custom provider extra_body lookup is ambiguous for provider=%r requested_provider=%r base_url=%r "
            "(%d matching entries: %s); refusing to guess",
            provider, requested_provider, target_url, len(route_entries),
            ", ".join(str(e.get("provider_key") or e.get("name") or "?") for e in route_entries),
        )
        return None

    entry = route_entries[0]
    extra_body = entry.get("extra_body")
    if not isinstance(extra_body, dict) or not extra_body:
        return None
    if str(entry.get("model", "") or "").strip():
        if _custom_provider_model_matches(model, entry):
            return dict(extra_body)
        return None
    return dict(extra_body)


def _merge_custom_provider_extra_body(agent, custom_providers: list[dict[str, Any]]) -> None:
    extra_body = _custom_provider_extra_body_for_agent(
        provider=agent.provider, model=agent.model, base_url=agent.base_url,
        custom_providers=custom_providers,
        requested_provider=getattr(agent, "requested_provider", "") or "",
    )
    if not extra_body:
        return
    overrides = dict(getattr(agent, "request_overrides", {}) or {})
    merged_extra_body = dict(extra_body)
    existing_extra_body = overrides.get("extra_body")
    if isinstance(existing_extra_body, dict):
        merged_extra_body.update(existing_extra_body)
    overrides["extra_body"] = merged_extra_body
    agent.request_overrides = overrides
