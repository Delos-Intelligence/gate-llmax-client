"""Gate MCP server — the minimum an agent needs to use Gate correctly.

Two kinds of tools, and the difference matters:

* **Free** — gateway metadata, no model ever runs, safe to call as often as you like:
  ``ping``, ``list_models``, ``list_plans``, ``model_plan_matrix``, ``plan_models``,
  ``model_in_plan``, ``prefer_list``, ``resolve``, ``heavy_test_cases``, ``verify_probes``,
  ``list_api_keys``, ``usage_errors``, ``usage_error_samples``, ``get_request_payload``,
  ``usage_latency``, ``usage_timeseries``, ``usage_stats``, ``usage_redirects``,
  ``fallback_health``, ``list_deployments``, ``usage_samples``, ``models_without_locales``,
  ``set_model_locales``, ``list_credentials``, ``list_providers``.
* **Spends real money and quota** — ``heavy_test`` and ``verify_profile``. The first hammers a
  model with the shapes it claims to serve; the second probes whether those claims are right.
  Never reach for either to check the gateway is up or that a model exists — that is what
  ``ping`` and ``resolve`` are for.
* **Mutates the catalog** (needs an admin key) — ``create_model``, ``update_model``,
  ``create_deployment``, ``update_deployment``, and ``set_model_locales``. ``create_model`` rejects
  anything half-built; after ``create_deployment`` qualify the endpoint with ``verify_profile`` +
  ``heavy_test`` before it carries real traffic. ``list_credentials`` / ``list_providers`` find the
  ids a deployment needs.

Config comes from the environment, falling back to the file ``gate-llmax agent install`` writes:
    GATE_BASE_URL   base URL of the Gate gateway (e.g. https://gate.example.com)
    GATE_API_KEY    a Gate API key. Plan tools need a **dev** key (the `dev` flag); model/resolve
                    tools work with any key.

Run it with ``gate-llmax agent mcp`` (stdio). Requires the ``agent`` extra: ``pip install
"gate-llmax[agent]"`` / ``uv add "gate-llmax[agent]"``.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import httpx

from gate_llmax.agent import credentials, lookup
from gate_llmax.agent.heavy_test import (
    DEFAULT_BUDGET_SECONDS,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_N,
    DEFAULT_OPERATION,
    DEFAULT_RATE_PER_MIN,
    case_catalogue,
    run_heavy_test,
)
from gate_llmax.agent.prefer import build_prefer_list
from gate_llmax.client import LLMClient
from gate_llmax.exceptions import LLMAuthError, LLMError
from gate_llmax.models.config import ModelInfo, ResolvedDeployment

try:
    try:
        from mcp.server.mcpserver import MCPServer
    except ModuleNotFoundError:
        from mcp.server.fastmcp import FastMCP as MCPServer  # ty: ignore[unresolved-import]  # mcp 1.x name
except ModuleNotFoundError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "The Gate MCP server needs the 'agent' extra. Install it with:\n"
        '    uv add "gate-llmax[agent]"   (or)   pip install "gate-llmax[agent]"'
    ) from exc

mcp = MCPServer("gate-llmax")

_DEV_HINT = "This tool needs a dev API key. Set GATE_API_KEY to a key whose `dev` flag is true."

_LOCALES = ("ar", "de", "en", "es", "fr", "it", "ja", "ko", "pt", "zh")


def _config() -> tuple[str, str]:
    base_url, api_key = credentials.resolve()
    if not base_url or not api_key:
        missing = ", ".join(n for n, v in (("GATE_BASE_URL", base_url), ("GATE_API_KEY", api_key)) if not v)
        raise RuntimeError(f"Missing gateway config: {missing}. Run `gate-llmax agent install` to set it.")
    return base_url, api_key


def _client() -> LLMClient:
    base_url, api_key = _config()
    return LLMClient(api_key=api_key, base_url=base_url)


def _dev_error(exc: Exception) -> str:
    """Turn an auth/permission failure into an actionable message for the agent."""
    text = str(exc)
    if isinstance(exc, LLMAuthError) or "403" in text or "dev" in text.lower():
        return f"{_DEV_HINT} (gateway said: {text})"
    return f"Gate request failed: {text}"


@mcp.tool()
async def ping() -> dict[str, Any]:
    """Free. Check the gateway is reachable and report which URL, key and plan access this server has.

    The first thing to call when something looks wrong: round-trip to the gateway, how many models
    it serves, and whether the configured key carries the ``dev`` flag the plan tools need. No
    model is called, so it costs nothing.
    """
    import time

    try:
        base_url, api_key = _config()
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}

    started = time.perf_counter()
    try:
        async with _client() as client:
            models = await client.list_models()
    except Exception as exc:  # any failure is the answer here, not an error to raise
        return {"ok": False, "base_url": base_url, "error": str(exc)}
    latency_ms = round((time.perf_counter() - started) * 1000)

    dev_key, dev_error = True, None
    try:
        async with _client() as client:
            await client.list_plans()
    except LLMError as exc:
        dev_key, dev_error = False, str(exc)

    return {
        "ok": True,
        "base_url": base_url,
        "api_key": f"…{api_key[-4:]}",
        "latency_ms": latency_ms,
        "models": len(models),
        "dev_key": dev_key,
        "dev_key_error": dev_error,
    }


@mcp.tool()
async def list_models(purpose: str | None = None, search: str | None = None) -> dict[str, Any]:
    """Free. Model names on the gateway, grouped by purpose then developer; ``deprecated`` lists those slated for removal.

    Args:
        purpose: keep one purpose (chat, embed, audio, vision, images, tts, audio_isolation, dubbing, video).
        search: keep names matching these words, closest first (``opus``, ``gemini flash``).

    Works with any API key; no model is called.
    """
    try:
        async with _client() as client:
            models = await client.list_models()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    if purpose:
        models = [m for m in models if m.purpose.value == purpose]
    if search:
        kept = set(lookup.search(search, [m.name for m in models]))
        models = [m for m in models if m.name in kept]
    grouped: dict[str, dict[str, list[str]]] = {}
    for model in models:
        developers = grouped.setdefault(model.purpose.value, {})
        developers.setdefault(lookup.developer_of(model.name, model.developer_id), []).append(model.name)
    for developers in grouped.values():
        for names in developers.values():
            names.sort()
    out: dict[str, Any] = {"count": len(models), "models": {p: dict(sorted(d.items())) for p, d in sorted(grouped.items())}}
    if deprecated := sorted(m.name for m in models if m.status == "DEPRECATED"):
        out["deprecated"] = deprecated
    return out


@mcp.tool()
async def list_plans() -> list[dict[str, Any]]:
    """Free. List the gateway's hosting plans (cost/infra tiers), ordered by ``sort_order``.

    A plan is a named preset of hosting providers. Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            plans = await client.list_plans()
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [p.model_dump(mode="json") for p in plans]


@mcp.tool()
async def model_plan_matrix(purpose: str | None = None) -> list[dict[str, Any]]:
    """Free. For every model, the plans it is reachable on (has a deployment on an admitted host).

    Pass ``purpose`` to filter. Needs a **dev** API key. This is the raw data behind
    ``plan_models``, ``model_in_plan`` and ``prefer_list``.
    """
    try:
        async with _client() as client:
            rows = await client.model_plan_matrix()
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    out = [r.model_dump(mode="json", exclude={"model_id"}) for r in rows]
    if purpose:
        out = [r for r in out if r.get("purpose") == purpose]
    return out


@mcp.tool()
async def plan_models(plan_id: str, purpose: str | None = None) -> dict[str, Any]:
    """Free. List the models reachable on a given plan (optionally filtered by ``purpose``).

    Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            rows = await client.model_plan_matrix()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    models = [r.model_name for r in rows if plan_id in r.available_plan_ids and (purpose is None or r.purpose.value == purpose)]
    return {"plan_id": plan_id, "purpose": purpose, "count": len(models), "models": sorted(models)}


@mcp.tool()
async def model_in_plan(model: str, plan_id: str) -> dict[str, Any]:
    """Free. Answer: is ``model`` reachable on ``plan_id``? Returns the model's full plan set too.

    Needs a **dev** API key. ``model`` is matched loosely, as in ``resolve``.
    """
    try:
        async with _client() as client:
            rows = await client.model_plan_matrix()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    found = lookup.pick(model, [r.model_name for r in rows])
    row = next((r for r in rows if r.model_name == found.name), None)
    if row is None:
        return {"model": model, "plan_id": plan_id, "found": False, "available": False, "closest": found.candidates}
    return {
        "model": row.model_name,
        "plan_id": plan_id,
        "found": True,
        "available": plan_id in row.available_plan_ids,
        "available_plan_ids": row.available_plan_ids,
    }


@mcp.tool()
async def prefer_list(
    purpose: str = "chat",
    plans: list[str] | None = None,
    prefer: list[str] | None = None,
    operation: str = "my-operation",
) -> dict[str, Any]:
    """Free. Build a ``call_prefer([...])`` fallback list that covers every plan an app serves.

    Use this whenever the app targets cosmos-style plans. The returned ``models`` list, passed to
    ``.call_prefer(models)``, tries the best models first and always reaches a model reachable on
    the caller's plan (unless a plan is in ``uncovered_plans``).

    Args:
        purpose: model purpose to build for (default ``chat``).
        plans: plan ids to cover, in fallback-tail priority order. Omit to cover every plan; pass
            the ids from ``list_plans`` (already sorted) to control ordering.
        prefer: model names to try first, in quality order. Coverage is still guaranteed after them.
        operation: operation tag used in the generated snippet.

    Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            matrix = await client.model_plan_matrix()
            if plans is None:
                plans = [p.id for p in await client.list_plans()]
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    result = build_prefer_list(matrix, purpose=purpose, plans=plans or None, prefer=prefer)
    return {
        "purpose": purpose,
        "models": result.models,
        "coverage": result.coverage,
        "uncovered_plans": result.uncovered_plans,
        "steps": [{"model": s.model, "covers": s.covers} for s in result.steps],
        "snippet": result.snippet(operation),
    }


def _deployment_line(dep: ResolvedDeployment) -> str:
    """One deployment as a single line: name, host, region, priority, status, and the id ``heavy_test(deployment=)`` takes."""
    where = "/".join(p for p in (dep.hosting_provider, dep.region, dep.country) if p)
    parts = [dep.name, f"@ {where}" if where else "", f"({dep.api_provider})", f"p{dep.priority}", dep.status, f"id={dep.id}"]
    line = " ".join(p for p in parts if p)
    return f"{line} — {dep.last_error}" if dep.last_error else line


def _model_details(info: ModelInfo | None) -> dict[str, Any]:
    """Prices, capabilities and dates of a model, with empty fields left out."""
    if info is None:
        return {}
    supports = [k.removeprefix("supports_") for k, v in info.capabilities.model_dump().items() if v]
    out: dict[str, Any] = {
        "status": info.status,
        "developer": lookup.developer_of(info.name, info.developer_id),
        "supports": supports,
        "usd_per_mtok": {"in": info.input_token_price, "out": info.output_token_price, "cached_in": info.input_cache_price},
        "max_tries": info.max_tries,
        "timeout": info.timeout,
        "created": lookup.short_date(info.created_at),
        "updated": lookup.short_date(info.updated_at),
    }
    if info.max_output_tokens:
        out["max_output_tokens"] = info.max_output_tokens
    if info.extra_attributes:
        out["extra_attributes"] = info.extra_attributes
    return {k: v for k, v in out.items() if v is not None}


@mcp.tool()
async def resolve(model: str, plan: str | None = None) -> dict[str, Any]:
    """Free. What a call to ``model`` would route to, plus that model's prices and capabilities. The way to look a model up.

    ``model`` need not be exact: ``opus 5`` finds ``claude-5-opus``. Too vague a query returns the
    three closest names instead of a resolution. Nothing is called, so this is free; any API key works.

    Args:
        model: registered name, alias, or a few words of one.
        plan: hosting plan to route under — deployments outside it are dropped from ``deployments``.
    """
    try:
        async with _client() as client:
            catalogue = await client.list_models()
            found = lookup.pick(model, [m.name for m in catalogue])
            if found.name is None and found.ambiguous:
                return {"query": model, "ambiguous": found.candidates, "hint": "several models match — resolve one of these names"}
            if found.name is None:
                return {"query": model, "found": False, "closest": found.candidates}
            resolved = await client.resolve(found.name, plan=plan)
    except LLMError as exc:
        return {"error": _dev_error(exc)}

    info = next((m for m in catalogue if m.name == resolved.resolved_model), None)
    out: dict[str, Any] = {"model": resolved.resolved_model, "purpose": resolved.purpose.value}
    if found.name and found.name.lower() != model.lower():
        out["matched_query"] = model
    if resolved.redirect_from:
        out["alias_of"] = resolved.redirect_from
    out |= _model_details(info)
    out["routing"] = resolved.selection_strategy
    out["deployments"] = [_deployment_line(d) for d in resolved.candidates]
    unroutable = [_deployment_line(d) for d in resolved.all_deployments if d.status != "ACTIVE"]
    if unroutable:
        out["unroutable"] = unroutable
    if resolved.fallbacks:
        out["fallbacks"] = " > ".join(r.model if r.deployment_count else f"{r.model}(no route)" for r in resolved.fallbacks)
    if not resolved.candidates:
        out["warning"] = "no routable deployment — a call to this model would fail"
    return out


@mcp.tool()
async def models_without_locales() -> dict[str, Any]:
    """Models missing a localized description in one or more tracked locales, with which ones. Needs a dev key.

    The list of gaps to fill with ``set_model_locales`` — how cosmos gets off hard-coded model copy.
    """
    try:
        async with _client() as client:
            gaps = await client.models_missing_locales()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {"locales": list(_LOCALES), "count": len(gaps), "models": gaps}


@mcp.tool()
async def set_model_locales(model: str, descriptions: dict[str, str], *, replace: bool = False) -> dict[str, Any]:
    """Edit a model's per-locale descriptions (merged; a blank value drops a locale). Needs a dev key.

    The display name stays the model's pretty name across locales — only the description is localized.

    Args:
        model: registered name, alias, or a few words of one.
        descriptions: locale code -> description, e.g. {"fr": "…", "de": "…"}. Locales: ar de en es fr it ja ko pt zh.
        replace: replace the whole translations map with these locales instead of merging into what is there.
    """
    unknown = sorted(set(descriptions) - set(_LOCALES))
    if unknown:
        return {"error": f"Unknown locale(s): {', '.join(unknown)}. Valid: {' '.join(_LOCALES)}"}
    try:
        async with _client() as client:
            catalogue = await client.list_models()
            found = lookup.pick(model, [m.name for m in catalogue])
            if found.name is None and found.ambiguous:
                return {"query": model, "ambiguous": found.candidates, "hint": "several models match — name one"}
            if found.name is None:
                return {"query": model, "found": False, "closest": found.candidates}
            info = next((m for m in catalogue if m.name == found.name), None)
            if info is None:
                return {"query": model, "found": False}
            updated = await client.set_model_locales(info.id, dict(descriptions), replace=replace)
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    raw = updated.get("translations")
    translations = raw if isinstance(raw, dict) else {}
    filled = [loc for loc in _LOCALES if isinstance(e := translations.get(loc), dict) and str(e.get("description") or "").strip()]
    return {"model": info.name, "filled": filled, "missing": [loc for loc in _LOCALES if loc not in filled]}


def _pick_model(query: str, catalogue: list[ModelInfo]) -> ModelInfo | None:
    """Resolve a model name/alias/fragment to its catalogue entry, or None if no single match."""
    found = lookup.pick(query, [m.name for m in catalogue])
    if found.name is None:
        return None
    return next((m for m in catalogue if m.name == found.name), None)


@mcp.tool()
async def create_model(
    name: str,
    developer_id: str,
    input_token_price: float,
    output_token_price: float,
    descriptions: dict[str, str],
    *,
    purpose: str = "chat",
    context_window: int | None = None,
    max_output_tokens: int | None = None,
    supports_tools: bool = False,
    supports_images: bool = False,
    supports_reasoning: bool = False,
    reasoning_efforts: list[str] | None = None,
    default_reasoning_effort: str | None = None,
    version_fallback: str | None = None,
    model_fallback: str | None = None,
    pretty_name: str | None = None,
    pricing_category: str = "normal",
    input_cache_price: float = 0.0,
    supports_temperature: bool = True,
) -> dict[str, Any]:
    """Mutates the catalog. Create a complete model — the gateway rejects anything half-built. Needs an admin key.

    A model is never created bare: supply at least one fallback, the capability/parameter flags, and a
    description for every one of the 10 locales. Prices are USD per 1M tokens. After this, add deployments
    with ``create_deployment`` — a model with no routable deployment cannot serve traffic.

    Args:
        name: public id callers use (must be unique).
        developer_id: who built it (a row in ``developers``).
        input_token_price: USD per 1M input tokens.
        output_token_price: USD per 1M output tokens.
        descriptions: locale code -> description; all 10 required (ar de en es fr it ja ko pt zh).
        purpose: chat (default), embed, decision, images, tts, audio, video, ...; chat needs context_window + max_output_tokens.
        context_window: prompt+completion ceiling; required for chat/embed/decision.
        max_output_tokens: output ceiling; required for chat.
        supports_tools: whether the model takes tool/function definitions.
        supports_images: vision — whether the model accepts image inputs.
        supports_reasoning: thinking — whether the model reasons; needs reasoning_efforts.
        reasoning_efforts: effort levels accepted; required when supports_reasoning is true.
        default_reasoning_effort: effort sent when the caller names none; must be one of reasoning_efforts.
        version_fallback: cheaper/older same-family model (name or alias), tried first.
        model_fallback: a model on another vendor/plan (name or alias) — the rung leaving the family.
        pretty_name: human-readable label, e.g. "Claude Opus 5.5".
        pricing_category: cost tier (normal / cheap).
        input_cache_price: USD per 1M cached input tokens.
        supports_temperature: false when the model 400s on temperature/top_p.
    """
    unknown = sorted(set(descriptions) - set(_LOCALES))
    if unknown:
        return {"error": f"Unknown locale(s): {', '.join(unknown)}. Valid: {' '.join(_LOCALES)}"}
    if version_fallback is None and model_fallback is None:
        return {"error": "at least one fallback is required: pass version_fallback and/or model_fallback (a model name)"}
    try:
        async with _client() as client:
            catalogue = await client.list_models()
            fallbacks: dict[str, str] = {}
            for field, ref in (("version_fallback", version_fallback), ("model_fallback", model_fallback)):
                if ref is None:
                    continue
                info = _pick_model(ref, catalogue)
                if info is None:
                    return {"error": f"{field}: no model matches {ref!r}"}
                fallbacks[field] = info.id
            payload: dict[str, Any] = {
                "name": name,
                "developer_id": developer_id,
                "purpose": purpose,
                "pretty_name": pretty_name,
                "pricing_category": pricing_category,
                "supports_tools": supports_tools,
                "supports_images": supports_images,
                "supports_reasoning": supports_reasoning,
                "input_token_price": input_token_price,
                "output_token_price": output_token_price,
                "input_cache_price": input_cache_price,
                "context_window": context_window,
                "max_output_tokens": max_output_tokens,
                "reasoning_efforts": reasoning_efforts,
                "default_reasoning_effort": default_reasoning_effort,
                "supports_temperature": supports_temperature,
                "translations": {loc: {"description": text} for loc, text in descriptions.items()},
                **fallbacks,
            }
            created = await client.create_model({k: v for k, v in payload.items() if v is not None})
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {
        "created": True,
        "id": created.get("id"),
        "name": created.get("name"),
        "next": (
            f"the model is INACTIVE (hidden) until verified. Add a deployment with create_deployment(model='{created.get('name')}', ...), "
            f"run verify_profile(model='{created.get('name')}') and apply its proposals until a run passes, "
            f"then update_model(model='{created.get('name')}', status='ACTIVE') and heavy_test(model='{created.get('name')}')."
        ),
    }


@mcp.tool()
async def create_deployment(
    model: str,
    api_provider_id: str,
    hosting_provider_id: str,
    credentials_id: str,
    name: str | None = None,
    provider_model_id: str = "",
    provider_region: str = "",
    priority: int = 1,
    ktpm: int | None = None,
    max_output_tokens: int | None = None,
    status: str = "INACTIVE",
) -> dict[str, Any]:
    """Mutates the catalog. Point one route at a model on one account. Needs an admin key.

    A new deployment is INACTIVE until a verification run passes on it: run ``verify_profile`` with
    ``deployment=<id>``, apply its proposals, re-run until it passes, then ``update_deployment(status="ACTIVE")``.
    ``heavy_test`` with ``deployment=<id>`` qualifies it under load; both reach the endpoint while INACTIVE.

    Args:
        model: the model this route serves (name or alias).
        api_provider_id: API dialect/adapter slug (e.g. openai, azure, anthropic) — how Gate speaks to it.
        hosting_provider_id: whose infra serves it (e.g. azure, bedrock, scaleway).
        credentials_id: the deployment_credentials account id (uuid) for that hosting provider.
        name: human label; defaults to the model name.
        provider_model_id: the id sent upstream (e.g. eu.anthropic.claude-sonnet-5); defaults to the model name.
        provider_region: wire region (e.g. eu-west-3, swedencentral); Bedrock/Azure need it or the row goes ERROR.
        priority: rotation priority bucket (>=1).
        ktpm: thousands of tokens/min — the rotation weight within the bucket.
        max_output_tokens: output ceiling this endpoint accepts; null inherits the model's.
        status: initial status; the gateway keeps a new row INACTIVE until a verification run passes.
    """
    try:
        async with _client() as client:
            info = _pick_model(model, await client.list_models())
            if info is None:
                return {"error": f"no model matches {model!r}"}
            payload: dict[str, Any] = {
                "model_id": info.id,
                "name": name or info.name,
                "api_provider_id": api_provider_id,
                "hosting_provider_id": hosting_provider_id,
                "credentials_id": credentials_id,
                "provider_model_id": provider_model_id,
                "provider_region": provider_region,
                "priority": priority,
                "status": status,
                "ktpm": ktpm,
                "max_output_tokens": max_output_tokens,
            }
            result = await client.create_deployment({k: v for k, v in payload.items() if v is not None})
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    deployment = result.get("deployment") if isinstance(result, dict) else None
    dep_id = deployment.get("id") if isinstance(deployment, dict) else None
    return {"created": True, "id": dep_id, "model": info.name, "next_steps": result.get("next_steps") if isinstance(result, dict) else None}


@mcp.tool()
async def update_deployment(
    deployment_id: str,
    priority: int | None = None,
    ktpm: int | None = None,
    max_output_tokens: int | None = None,
    status: str | None = None,
    input_token_price: float | None = None,
    output_token_price: float | None = None,
    input_cache_price: float | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Mutates the catalog. Change a deployment's priority, ktpm, output ceiling, prices or status. Needs an admin key.

    Only the arguments you pass are changed. The id comes from ``create_deployment``'s result or the dashboard.
    Prices are USD per 1M tokens and override the model's for this one endpoint. ``status="ACTIVE"`` is refused
    (409) until a ``verify_profile`` run passes on this deployment; ``force=True`` activates it regardless.

    Args:
        deployment_id: the deployment's uuid.
        priority: rotation priority bucket (>=1).
        ktpm: thousands of tokens/min — the rotation weight in the bucket.
        max_output_tokens: output ceiling this endpoint accepts.
        status: ACTIVE, INACTIVE, TEMPORARY_ERROR, RATE_LIMITED, ... (only ACTIVE/TEMPORARY_ERROR/RATE_LIMITED route).
        input_token_price: USD/1M input tokens override for this endpoint.
        output_token_price: USD/1M output tokens override for this endpoint.
        input_cache_price: USD/1M cached input tokens override for this endpoint.
        force: activate without a passing verification run (say why in the conversation).
    """
    pairs = (
        ("priority", priority),
        ("ktpm", ktpm),
        ("max_output_tokens", max_output_tokens),
        ("status", status),
        ("input_token_price", input_token_price),
        ("output_token_price", output_token_price),
        ("input_cache_price", input_cache_price),
        ("force", force or None),
    )
    changes: dict[str, Any] = {k: v for k, v in pairs if v is not None}
    if not changes:
        return {"error": "nothing to change: pass at least one field (priority, ktpm, max_output_tokens, status, or a price)"}
    try:
        async with _client() as client:
            updated = await client.update_deployment(deployment_id, changes)
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {"updated": True, "id": updated.get("id"), "changed": sorted(changes)}


@mcp.tool()
async def update_model(
    model: str,
    input_token_price: float | None = None,
    output_token_price: float | None = None,
    input_cache_price: float | None = None,
    pricing_category: str | None = None,
    status: str | None = None,
    reasoning_efforts: list[str] | None = None,
    default_reasoning_effort: str | None = None,
    supports_prompt_cache_key: bool | None = None,
    extra_attributes: dict[str, Any] | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Mutates the catalog. Adjust a model's prices, cost tier, lifecycle status, reasoning ladder or traits. Needs an admin key.

    Prices are USD per 1M tokens and apply to every deployment that does not override them. ``extra_attributes`` is merged
    into the row's existing map (typed traits live there: see ``ModelTraits``); pass a key as null to drop it. A model is
    created INACTIVE (hidden from listings); ``status="ACTIVE"`` is refused until a ``verify_profile`` run passes on it,
    unless ``force=True``.

    Args:
        model: registered name, alias, or a few words of one.
        input_token_price: USD/1M input tokens.
        output_token_price: USD/1M output tokens.
        input_cache_price: USD/1M cached input tokens.
        pricing_category: cost tier (normal / cheap).
        status: INACTIVE (unverified, hidden), ACTIVE (needs a passing run), DEPRECATED (listed, flagged) or RETIRED (hidden).
        reasoning_efforts: the effort levels the model accepts, cheapest first.
        default_reasoning_effort: the level sent when the caller names none.
        supports_prompt_cache_key: whether the model understands OpenAI's prompt_cache_key.
        extra_attributes: trait and attribute keys to merge into the row.
        force: activate without a passing verification run (say why in the conversation).
    """
    pairs = (
        ("input_token_price", input_token_price),
        ("output_token_price", output_token_price),
        ("input_cache_price", input_cache_price),
        ("pricing_category", pricing_category),
        ("status", status.upper() if status else None),
        ("reasoning_efforts", reasoning_efforts),
        ("default_reasoning_effort", default_reasoning_effort),
        ("supports_prompt_cache_key", supports_prompt_cache_key),
        ("extra_attributes", extra_attributes),
        ("force", force or None),
    )
    changes: dict[str, Any] = {k: v for k, v in pairs if v is not None}
    if not changes:
        return {"error": "nothing to change: pass at least one of " + ", ".join(k for k, _ in pairs)}
    try:
        async with _client() as client:
            info = _pick_model(model, await client.list_models())
            if info is None:
                return {"error": f"no model matches {model!r}"}
            updated = await client.update_model(info.id, changes)
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {
        "updated": True,
        "model": info.name,
        "changed": sorted(changes),
        "prices": {k: updated.get(k) for k in ("input_token_price", "output_token_price", "input_cache_price")},
        "status": updated.get("status"),
    }


@mcp.tool()
async def list_credentials() -> dict[str, Any]:
    """Free. Credential accounts you can deploy against — name, hosting provider and deployment count only. Needs an admin key.

    Never returns api keys or endpoints. Use it to find the credentials_id and hosting_provider_id for ``create_deployment``
    (e.g. the OpenRouter account to add a new OpenRouter model to).
    """
    try:
        async with _client() as client:
            creds = await client.admin_credentials()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {"count": len(creds), "credentials": creds}


@mcp.tool()
async def list_providers() -> dict[str, Any]:
    """Free. The API dialects and infra providers a deployment can use, for ``create_deployment``. Needs an admin key."""
    try:
        async with _client() as client:
            api = await client.admin_api_providers()
            hosting = await client.admin_hosting_providers()
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return {"api_providers": api, "hosting_providers": hosting}


@mcp.tool()
async def heavy_test_cases() -> list[dict[str, Any]]:
    """Free. List the request shapes ``heavy_test`` can run (id, intent, tags, required capabilities).

    Use it to pick a ``only=[...]`` subset before spending money on a full run. No gateway call.
    """
    return case_catalogue()


@mcp.tool()
async def heavy_test(
    model: str,
    n: int = DEFAULT_N,
    rate: float = DEFAULT_RATE_PER_MIN,
    plan: str | None = None,
    deployment: str | None = None,
    only: list[str] | None = None,
    operation: str = DEFAULT_OPERATION,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
    *,
    include_runs: bool = False,
) -> dict[str, Any]:
    """SPENDS REAL MONEY. Hammer one chat model with every request shape it can serve, report what broke.

    This is the only tool here that calls a model. Use it deliberately — qualifying a model
    before it goes in front of users, or proving a suspected regression. To check the gateway is
    up use ``ping``; to check a model exists and has a deployment use ``resolve``; to see what the
    suite would run use ``heavy_test_cases``. None of those cost anything. For a cheap first
    signal, run the single smoke case once: ``heavy_test(model, n=1, only=["smoke"])``.

    ``deployment`` (a uuid from ``resolve``) pins every request in the suite to one endpoint,
    routable even while it is INACTIVE and with the fallback chain switched off — that is how a
    freshly added deployment is qualified before it takes production rotation.

    The suite is capability-matched: a model with ``supports_images`` gets the vision cases, one
    with ``supports_tools`` the tool-call cases, and so on (``heavy_test_cases`` lists them all),
    so a multimodal model is genuinely tested harder than a text-only one. Each answer is judged
    against declarative expectations — did the tool call fire, did the JSON parse, did the stop
    sequence hold, did the stream truncate with ``finish_reason=length``.

    **This spends real money and real quota**: it issues ``n x len(selected cases)`` requests
    (~20 cases for a fully capable model, so n=5 is ~100 calls) and takes roughly
    ``total / rate`` minutes. Launches are paced, not serialized: one request goes out every
    ``60 / rate`` seconds whatever the previous one is doing, so slow answers overlap the way
    production traffic does.

    Args:
        model: chat model name as registered on the gateway (e.g. ``gpt-5.6-terra``).
        n: how many times to replay the whole suite. Default 5.
        rate: launch rate in requests per minute. Default 6 (one every 10 seconds).
        plan: optional hosting plan to route under; ignored when ``deployment`` is set.
        deployment: deployment id (uuid, from ``resolve``) to pin every request to. Needs a **dev** key.
        only: restrict to these case ids or tags (e.g. ``["tools"]``, ``["smoke", "streaming"]``).
        operation: usage tag written to the gateway usage log.
        max_concurrency: ceiling on in-flight requests.
        budget_seconds: stop launching new requests after this much wall-clock (in-flight ones finish).
        include_runs: return every individual run record, not just the summary and the failures.

    Returns:
        Pass rate and status breakdown, latency and TTFT percentiles, token/cost totals, a
        per-case table, which deployments served the traffic, a determinism check, and the
        failing runs with their reasons. Works with any API key; ``deployment`` needs a dev one.
        With ``deployment`` set, ``deployment_pin`` says whether the pin actually held.
    """
    try:
        async with _client() as client:
            return await run_heavy_test(
                client,
                model,
                n=n,
                rate=rate,
                plan=plan,
                deployment=deployment,
                only=only,
                operation=operation,
                max_concurrency=max_concurrency,
                budget_seconds=budget_seconds,
                include_runs=include_runs,
            )
    except LLMError as exc:
        return {"error": _dev_error(exc)}


def _verify_digest(profile: dict[str, Any]) -> dict[str, Any]:
    """Keep the features whose verdict is not plain ``ok`` — the rest is noise once a run passes."""
    return {
        "model": profile.get("model"),
        "run_id": profile.get("run_id"),
        "run_status": profile.get("run_status"),
        "declared": profile.get("declared"),
        "endpoints": [f"{e['hosting_provider']} ({e['name']})" for e in profile.get("endpoints", [])],
        "verdict_counts": dict(Counter(dim["verdict"] for dim in profile.get("dimensions", []))),
        "needs_attention": [dim for dim in profile.get("dimensions", []) if dim.get("verdict") != "ok"],
        "proposals": profile.get("proposals"),
        "code_findings": profile.get("code_findings"),
        "cost_usd": profile.get("cost_usd"),
        "duration_s": profile.get("duration_s"),
    }


@mcp.tool()
async def verify_probes(purpose: str = "chat", model: str | None = None) -> list[dict[str, Any]]:
    """Free. List the probes ``verify_profile`` runs (id, dimension, section, intent, the flag each speaks to).

    Media suites depend on the model's traits (its listed sizes, resolutions...), so pass ``model`` for those.
    Use it to pick an ``only=[...]`` subset before spending money. Needs a dev key but calls no model.

    Args:
        purpose: chat (default), vision, audio, tts, images, video, embed, ocr, decision, moderation, audio_isolation, speech_to_speech.
        model: a registered model name; its own suite is returned and ``purpose`` is ignored.
    """
    try:
        async with _client() as client:
            return await client.verify_probes(purpose=purpose, model=model)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]


@mcp.tool()
async def verify_profile(
    model: str,
    only: list[str] | None = None,
    *,
    deployment: str | None = None,
    every_replica: bool = False,
    include_parked: bool = False,
    full: bool = False,
) -> dict[str, Any]:
    """SPENDS REAL MONEY. Probe what a model's endpoints really accept, diff it against the catalog, and record the run.

    The run is stored on the gateway; a run that passes is what unlocks ``status="ACTIVE"`` on the deployment
    (or on the model). Chat models get the full feature suite; media models get their own (transcription formats
    and diarization, image sizes and qualities, video resolutions, embedding batches, OCR, decisions...).
    For every feature it works out what Gate would do to the request, then finds out whether it had to:

    - ``ok`` — Gate forwards it and the endpoint honours it.
    - ``over_restricted`` — Gate narrows or blocks it, but the endpoint accepts it.
    - ``under_restricted`` / ``not_honoured`` — Gate forwards it, the endpoint refuses or ignores it.
    - ``restriction_ok`` — Gate narrows it and the endpoint refuses it too.
    - ``unverifiable`` — Gate narrows it and this adapter offers no way to send it anyway.

    Restrictions living in the catalog (``supports_images`` / ``supports_tools`` /
    ``supports_reasoning`` / ``reasoning_efforts``) come back as ``proposals``: exact column writes
    an admin can apply from the dashboard. Restrictions living in Gate's own code come back as
    ``code_findings`` instead — no catalog write fixes those, they need a patch. This tool never
    writes anything.

    **Costs real money**: one live completion per probe per endpoint (~25 probes, so a few tenths
    of a cent and about a minute per hosting provider). ``verify_probes`` lists them for free.

    Args:
        model: model name as registered on the gateway.
        only: restrict to these probe ids or dimensions (e.g. ``["images", "reasoning_efforts"]``).
        deployment: one deployment id to verify (reached whatever its status); default is one per hosting provider.
        every_replica: probe every deployment instead of one per hosting provider.
        include_parked: probe non-ACTIVE deployments too.
        full: return every probe run, not just the features needing attention.

    Returns:
        The per-feature verdicts that are not ``ok``, the proposed catalog writes, the code-level
        findings, and what the run cost. Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            profile = await client.verify_profile(
                model, only=only, deployment=deployment, every_replica=every_replica, include_parked=include_parked
            )
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return profile if full else _verify_digest(profile)


# ---------------------------------------------------------------------------
# Usage insights — what is failing on the gateway, and how to reproduce it.
# All four need a **dev** API key, and all four see every key, not just this one.
# ---------------------------------------------------------------------------


@mcp.tool()
async def list_api_keys() -> list[dict[str, Any]]:
    """Free. List the gateway's API key names (never the secrets).

    The usage tools below are addressed by key *name* — ``key="k8s cosmos prod"`` — so start
    here when you do not already know the exact name. Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            return [k.model_dump(mode="json") for k in await client.list_api_key_names()]
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]


@mcp.tool()
async def usage_errors(
    since: str = "24h",
    keys: list[str] | None = None,
    models: list[str] | None = None,
    operations: list[str] | None = None,
    statuses: list[str] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Free. What failed on the gateway in a window, grouped and worst first.

    The first thing to reach for when an app reports errors: it answers "how many, of what
    kind, on which model and which key", and each group carries the most recent provider
    message, so a count becomes a diagnosis in one call. No model runs; metadata only.

    Args:
        since: Duration (``1h``, ``24h``, ``7d``, ``2w``, ``90m``) or an ISO timestamp.
            Maximum 90 days.
        keys: API key **names** to restrict to (see ``list_api_keys``). Omit for all keys.
            An unknown name is an error, not an empty result — a typo cannot read as
            "nothing failed on that key".
        models: Model names to keep.
        operations: ``operation`` tags to keep (the caller-supplied label on each call).
        statuses: OutputStatus values to keep, e.g. ``["TIMEOUT", "RATE_LIMIT"]``.
        limit: Maximum groups returned (they are sorted worst first, so the head is the
            part that matters).

    Returns:
        The window, ``total_failures``, a ``by_status`` histogram, and ``groups`` — each with
        calls, cost, first/last seen, a ``sample_detail`` message, how many are ``replayable``
        and a ``sample_log_id`` to hand to ``get_request_payload``. Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            report = await client.usage_errors(
                since=since,
                keys=keys,
                models=models,
                operations=operations,
                statuses=statuses,
                limit=limit,
            )
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return report.model_dump(mode="json")


@mcp.tool()
async def usage_error_samples(
    since: str = "24h",
    keys: list[str] | None = None,
    statuses: list[str] | None = None,
    operations: list[str] | None = None,
    search: str | None = None,
    limit: int = 20,
    *,
    replayable_only: bool = False,
) -> list[dict[str, Any]]:
    """Free. Individual failed calls, newest first — the raw messages behind the counts.

    Use after ``usage_errors`` when you need the actual wording of a failure, or to find a
    specific one: ``search="context length"`` matches a substring of the provider's message.
    Set ``replayable_only=True`` to keep only failures whose request body was captured.

    Args:
        since: Duration or ISO timestamp, as in ``usage_errors``.
        keys: API key **names** to restrict to. Omit for all keys.
        statuses: OutputStatus values to keep.
        operations: ``operation`` tags to keep.
        search: Substring the provider's error message must contain.
        replayable_only: Keep only failures that can be replayed via ``get_request_payload``.
        limit: Maximum rows (max 200).

    Returns:
        One row per failed call: timestamp, status, the provider's message, model, key,
        deployment, timings, tokens, and whether its body was captured. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            samples = await client.usage_error_samples(
                since=since,
                keys=keys,
                statuses=statuses,
                operations=operations,
                search=search,
                replayable_only=replayable_only,
                limit=limit,
            )
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [s.model_dump(mode="json") for s in samples]


@mcp.tool()
async def get_request_payload(log_id: str) -> dict[str, Any]:
    """Free. The request body behind a failed call, ready to send again.

    This is what turns "it failed" into "here is the exact request that failed": POST the
    returned ``payload`` to the returned ``endpoint`` to reproduce it. Get a ``log_id`` from
    ``usage_errors`` (``sample_log_id``) or ``usage_error_samples`` (``id``).

    Bodies are stored only for failures that actually reached a provider — a routing refusal
    has nothing to replay, and successes are not captured at all. Base64 attachments were
    replaced by size markers when the row was written, so a payload with images replays as
    text unless you re-attach them.

    Note this returns the prompt as it was sent, including any tool schemas.

    Args:
        log_id: The usage log id.

    Returns:
        ``payload`` (the body), ``endpoint`` (where to POST it), plus the status, the
        provider's error message and the model. Needs a **dev** API key.
    """
    try:
        async with _client() as client:
            return (await client.usage_payload(log_id)).model_dump(mode="json")
    except LLMError as exc:
        return {"error": _dev_error(exc)}


def _short_ts(value: datetime) -> str:
    """``2026-07-28T09:18:50+00:00`` → ``07-28 09:18`` (UTC; windows are ≤90 days, the year is noise)."""
    return value.astimezone(UTC).strftime("%m-%d %H:%M")


def _lean(row: dict[str, Any]) -> dict[str, Any]:
    """Drop None / empty fields — in these tools' output, absent always means zero or none."""
    return {k: v for k, v in row.items() if v is not None and v not in ("", {}, [])}


@mcp.tool()
async def usage_latency(
    since: str = "7d",
    group: str = "model",
    models: list[str] | None = None,
    deployments: list[str] | None = None,
    hosting_providers: list[str] | None = None,
    keys: list[str] | None = None,
    statuses: list[str] | None = None,
    buckets: list[int] | None = None,
    min_calls: int = 1,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Free. TTFT/duration percentiles and decode speed per model or deployment, busiest first.

    The tool for "is X slow" and "who serves X fastest": compare models or deployments over a
    window, on successful calls by default. Pass ``buckets`` (input-token edges, e.g.
    ``[2000, 20000]``) to split each group by prompt size — a high TTFT on tiny prompts is
    upstream queueing, one that grows with size is prefill.

    Args:
        since: Duration (``7d``, ``24h``) or ISO timestamp. Max 90 days.
        group: ``model`` or ``deployment``.
        models: Model names to keep (unknown name = error, not empty result).
        deployments: Deployment names to keep.
        hosting_providers: Hosting provider ids to keep, e.g. ``["openrouter"]``.
        keys: API key **names** to keep (see ``list_api_keys``).
        statuses: Statuses to aggregate; default SUCCESS only.
        buckets: Ascending input-token edges splitting each group by prompt size.
        min_calls: Hide groups with fewer calls.
        limit: Maximum rows.

    Returns:
        Rows with calls, avg_in/avg_out tokens, ttft_p50/p90/p99 and dur_p50/p90 (ms), tok_s
        (decode tokens/second), and ttft_calls / stream_calls (the TTFT coverage). Absent field =
        none. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            rows = await client.usage_latency(
                since=since,
                group=group,
                models=models,
                deployments=deployments,
                hosting_providers=hosting_providers,
                keys=keys,
                statuses=statuses,
                buckets=buckets,
                min_calls=min_calls,
                limit=limit,
            )
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {
                "model": r.model,
                "deployment": r.deployment,
                "bucket": r.bucket,
                "calls": r.calls,
                "avg_in": r.avg_input,
                "avg_out": r.avg_output,
                "ttft_p50": r.ttft_p50,
                "ttft_p90": r.ttft_p90,
                "ttft_p99": r.ttft_p99,
                "dur_p50": r.dur_p50,
                "dur_p90": r.dur_p90,
                "tok_s": r.decode_tps,
                "ttft_calls": r.ttft_calls or None,
                "stream_calls": r.stream_calls or None,
            }
        )
        for r in rows
    ]


@mcp.tool()
async def usage_timeseries(
    since: str = "24h",
    interval: str = "1h",
    models: list[str] | None = None,
    deployments: list[str] | None = None,
    hosting_providers: list[str] | None = None,
    keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Free. Calls, failures, median TTFT and duration, and cost per time bucket — when did it change.

    The tool for "did it start at 09:15" and "is it getting worse": one row per ``interval``
    bucket over the window. Client cancellations are not counted as failures.

    Args:
        since: Duration or ISO timestamp. Max 90 days.
        interval: Bucket width — ``5m``, ``1h``, ``1d``. Window is capped at 500 buckets.
        models: Model names to keep.
        deployments: Deployment names to keep.
        hosting_providers: Hosting provider ids to keep.
        keys: API key **names** to keep (see ``list_api_keys``).

    Returns:
        Rows ``{t: "MM-DD HH:MM" (UTC), calls, fail, ttft_p50, dur_p50, in_tok, out_tok, cost}``;
        the two medians are absent past a week at ``1h`` or ``1d``. Absent field = zero. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            points = await client.usage_timeseries(
                since=since,
                interval=interval,
                models=models,
                deployments=deployments,
                hosting_providers=hosting_providers,
                keys=keys,
            )
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {
                "t": _short_ts(p.t),
                "calls": p.calls,
                "fail": p.failures or None,
                "ttft_p50": p.ttft_p50,
                "dur_p50": p.dur_p50,
                "in_tok": p.input_tokens or None,
                "out_tok": p.output_tokens or None,
                "cost": round(p.cost, 4) or None,
            }
        )
        for p in points
    ]


@mcp.tool()
async def usage_stats(
    since: str = "24h",
    group: str = "model",
    models: list[str] | None = None,
    keys: list[str] | None = None,
    operations: list[str] | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Free. Volume, error rate and spend per model, key or operation — busiest first.

    The denominators ``usage_errors`` lacks: "22 failures" only matters next to "of how many
    calls". ``err_rate`` excludes client cancellations; ``by_status`` shows every non-success
    status including those.

    Args:
        since: Duration or ISO timestamp. Max 90 days.
        group: ``model``, ``key``, ``operation``, or ``model+operation`` to compare models on the same task.
        models: Model names to keep.
        keys: API key **names** to keep.
        operations: ``operation`` tags to keep.
        limit: Maximum rows.

    Returns:
        Rows ``{name, calls, fail, err_rate, cost, in_tok, cached_tok, out_tok, reason_tok, by_status}``.
        Absent field = zero. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            rows = await client.usage_stats(since=since, group=group, models=models, keys=keys, operations=operations, limit=limit)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {
                "name": r.name,
                "calls": r.calls,
                "fail": r.failures or None,
                "err_rate": r.error_rate or None,
                "cost": round(r.cost, 4) or None,
                "in_tok": r.input_tokens or None,
                "cached_tok": r.cached_input_tokens or None,
                "out_tok": r.output_tokens or None,
                "reason_tok": r.reasoning_tokens or None,
                "by_status": r.by_status or None,
            }
        )
        for r in rows
    ]


@mcp.tool()
async def usage_redirects(since: str = "24h", limit: int = 20) -> dict[str, Any]:
    """Free. Calls served on a model other than the one requested — the way to catch a fallback costing more than its primary.

    Args:
        since: Duration or ISO timestamp. Long windows can time out; start at ``8h``.
        limit: Maximum requested -> served pairs.

    Returns:
        ``{total, redirected, share, by_kind, pairs}``; each pair ``{kind, requested, served, calls, cost}``
        where ``kind`` is ``alias`` or ``fallback``. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            report = await client.usage_redirects(since=since, limit=limit)
    except LLMError as exc:
        return {"error": _dev_error(exc)}
    return _lean(
        {
            "total": report.total,
            "redirected": report.redirected,
            "share": report.share or None,
            "by_kind": report.by_kind or None,
            "pairs": [
                _lean({"kind": p.kind, "requested": p.requested, "served": p.served, "calls": p.calls, "cost": round(p.cost, 2) or None})
                for p in report.pairs
            ],
        }
    )


@mcp.tool()
async def fallback_health(purpose: str = "chat") -> list[dict[str, Any]]:
    """Free. Models whose fallback chain cannot catch them — no chain, a dangling id, or no rung reachable on a plan they serve.

    A rung only counts on a plan whose hosting providers admit it, so an openrouter-only rung is
    invisible to a plan without openrouter. Empty result = every chain is sound.

    Args:
        purpose: Model purpose to audit.

    Returns:
        Rows ``{model, chain, problems, uncovered_plans}``, worst first. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            rows = await client.fallback_health(purpose=purpose)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {"model": r.model, "chain": " > ".join(r.chain) or None, "problems": r.problems, "uncovered_plans": r.uncovered_plans or None}
        )
        for r in rows
    ]


@mcp.tool()
async def list_deployments(
    models: list[str] | None = None,
    hosting_providers: list[str] | None = None,
    statuses: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Free. Deployment configuration + health, by name — what the catalog routes to and how.

    Read-only and secret-free: shows ``provider_model_id`` (what actually goes upstream),
    ``extra_body`` (per-deployment request overrides, e.g. an OpenRouter sub-provider pin),
    price/output-token overrides, and health (status, last_error, since when — shown for
    non-ACTIVE deployments).

    Args:
        models: Model names to keep.
        hosting_providers: Hosting provider ids to keep, e.g. ``["openrouter"]``.
        statuses: Deployment statuses to keep, e.g. ``["ERROR"]``.

    Returns:
        One row per deployment, sorted by model then priority. Absent field = none/inherited.
        Needs a **dev** key.
    """
    try:
        async with _client() as client:
            rows = await client.list_deployments(models=models, hosting_providers=hosting_providers, statuses=statuses)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {
                "deployment": r.deployment,
                "model": r.model,
                "hosting": r.hosting_provider,
                "status": r.status,
                "priority": r.priority,
                "provider_model_id": r.provider_model_id,
                "region": r.region or None,
                "extra_body": r.extra_body or None,
                "max_out": r.max_output_tokens,
                "price_in": r.input_token_price,
                "price_out": r.output_token_price,
                "price_cache": r.input_cache_price,
                "last_error": r.last_error,
                "since": _short_ts(r.status_since) if r.status_since and r.status != "ACTIVE" else None,
            }
        )
        for r in rows
    ]


@mcp.tool()
async def usage_samples(
    since: str = "24h",
    keys: list[str] | None = None,
    models: list[str] | None = None,
    deployments: list[str] | None = None,
    statuses: list[str] | None = None,
    operations: list[str] | None = None,
    search: str | None = None,
    min_ttft_ms: int | None = None,
    min_duration_ms: int | None = None,
    limit: int = 20,
    *,
    include_route: bool = False,
    include_preview: bool = False,
    replayable_only: bool = False,
) -> list[dict[str, Any]]:
    """Free. Individual calls with their timings, newest first — successes included on demand.

    ``usage_error_samples`` generalized: ``statuses=["SUCCESS"], min_ttft_ms=8000`` shows the
    actual slow calls behind a bad percentile; ``include_route=True`` attaches the route trace
    (aliases, fallbacks, retries) that explains where the time went.

    Args:
        since: Duration or ISO timestamp. Max 90 days.
        keys: API key **names** to keep.
        models: Model names to keep.
        deployments: Deployment names to keep.
        statuses: Statuses to keep — ``SUCCESS`` allowed; default is all failures.
        operations: ``operation`` tags to keep.
        search: Substring the error message must contain.
        min_ttft_ms: Keep calls whose time-to-first-token was at least this.
        min_duration_ms: Keep calls that took at least this long overall.
        include_route: Attach the route trace.
        include_preview: Attach the stripped request preview.
        replayable_only: Keep only calls whose request body was captured.
        limit: Maximum rows (max 200).

    Returns:
        Rows with ``at`` (UTC), status, names, timings and tokens; ``id`` only when the call is
        replayable via ``get_request_payload``. Absent field = zero/none. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            samples = await client.usage_samples(
                since=since,
                keys=keys,
                models=models,
                deployments=deployments,
                statuses=statuses,
                operations=operations,
                search=search,
                min_ttft_ms=min_ttft_ms,
                min_duration_ms=min_duration_ms,
                include_route=include_route,
                include_preview=include_preview,
                replayable_only=replayable_only,
                limit=limit,
            )
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return [
        _lean(
            {
                "at": _short_ts(s.created_at),
                "status": s.status,
                "detail": s.detail or None,
                "model": s.model,
                "key": s.api_key,
                "deployment": s.deployment,
                "op": s.operation or None,
                "type": s.request_type or None,
                "dur_ms": s.duration_ms or None,
                "ttft_ms": s.ttft_ms,
                "in_tok": s.input_tokens or None,
                "out_tok": s.output_tokens or None,
                "reason_tok": s.reasoning_tokens or None,
                "finish": s.finish_reason or None,
                "route": s.route,
                "preview": s.request_preview,
                "id": s.id if s.replayable else None,
            }
        )
        for s in samples
    ]


_LISTED_FIELDS = ("slug", "name", "type", "enabled", "auth_type", "url", "description", "has_delos_key", "delos_key_for")


@mcp.tool()
async def list_mcp_servers() -> list[dict[str, Any]]:
    """Free. Every MCP server the gateway exposes — slug, name, type (builtin/json/handmade), enabled.

    Secret-free: credentials are never returned. This is the MCP counterpart of ``list_deployments``.

    Returns:
        Rows ``{slug, name, type, enabled, auth_type, url, description, has_delos_key, delos_key_for}``, sorted by type
        then slug; ``get_mcp_server`` gives a row's config and instructions. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            rows = await client.list_mcp_servers()
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]
    return sorted(({key: row.get(key) for key in _LISTED_FIELDS} for row in rows), key=lambda r: (str(r["type"]), str(r["slug"])))


_MCP_EDIT_HINT = "This tool needs a gate API key with the `mcp_edit` flag, which the gate admin sets on the key."
_HTTP_FORBIDDEN = 403
_FAILURES = (LLMError, httpx.HTTPError)
# Delos's own key, what reaches every worker and how every org's members sign in stay in the gate admin, on its own probes.
_GUARDED_CONFIG_KEYS = frozenset(
    {"delos_key_credential_id", "delos_key_for", "auto_connect_all", "suggested_for", "delos_auto_connect", "ema_audience"}
)
# The gate drops `config.headers` on save: a fixed header belongs in the spec or in the credential.
_DROPPED_CONFIG_KEYS = frozenset({"headers"})
# A json row's spec is the vendor's: replaced whole, and its route and field names are never read as our secrets.
_OPAQUE_CONFIG_KEYS = frozenset({"openapi"})
_SECRET_NAMES = frozenset({"api_key", "apikey", "x-api-key", "authorization", "secret_key", "private_key", "access_key"})
_SECRET_ENDINGS = ("secret", "token", "password")
_ROW_TYPES = frozenset({"builtin", "handmade", "json"})
_AUTH_TYPES = frozenset({"oauth", "api_key", "none"})
_CARD_FIELDS = ("icon", "category_id", "description", "instructions")
_LIVE_DELAY = "The gate pods remount within 5 minutes and cosmos rereads the catalogue within 5 minutes."


def _edit_error(exc: Exception) -> str:
    status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
    if isinstance(exc, LLMAuthError) or status == _HTTP_FORBIDDEN:
        return f"{_MCP_EDIT_HINT} (gateway said: {exc})"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Gate answered {status}: {exc.response.text[:300]}"
    return f"Gate request failed: {exc}"


def _is_secret(key: str) -> bool:
    lowered = key.lower()
    return lowered in _SECRET_NAMES or lowered.endswith(_SECRET_ENDINGS) or "secret" in lowered or "private" in lowered


def _masked(value: Any, key: str = "") -> Any:
    if value and not isinstance(value, bool) and key and (_is_secret(key) or key.lower() in _DROPPED_CONFIG_KEYS):
        return "***"
    if isinstance(value, dict):
        return {k: _masked(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_masked(item) for item in value]
    return value


def _row_view(row: dict[str, Any]) -> dict[str, Any]:
    view = {key: _masked(value, key) for key, value in row.items() if key != "icon"}
    view["has_icon"] = bool(row.get("icon"))
    config = view.get("config")
    if isinstance(config, dict) and isinstance(spec := config.get("openapi"), dict):
        config["openapi"] = {"title": (spec.get("info") or {}).get("title"), "paths": len(spec.get("paths") or {})}
    return view


def _refused_config_keys(config: dict[str, Any] | None, at: str = "") -> list[str]:
    refused: list[str] = []
    for key, value in (config or {}).items():
        lowered = key.lower()
        if lowered in _GUARDED_CONFIG_KEYS or lowered in _DROPPED_CONFIG_KEYS or _is_secret(key):
            refused.append(f"{at}{key}")
        elif lowered not in _OPAQUE_CONFIG_KEYS:
            refused += _refused_nested(value, f"{at}{key}")
    return sorted(refused)


def _refused_nested(value: Any, path: str) -> list[str]:
    if isinstance(value, dict):
        return _refused_config_keys(value, f"{path}.")
    if isinstance(value, list):
        return [key for index, item in enumerate(value) for key in _refused_nested(item, f"{path}[{index}]")]
    return []


def _refusal(keys: list[str]) -> str:
    return (
        f"refused config keys {keys}: Delos keys, secrets, headers, what reaches every worker and Delos Auto Connect "
        "are set in the gate admin, not from here"
    )


def _merged(stored: Any, new: Any) -> Any:
    """*new* over *stored*, nested objects included: the gate merges one level only, so a partial `oauth` would wipe the rest."""
    if not (isinstance(stored, dict) and isinstance(new, dict)):
        return new
    merged = dict(stored)
    for key, value in new.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = _merged(stored.get(key), value)
    return merged


def _missing_card(row: dict[str, Any]) -> list[str]:
    served_by_client = (row.get("config") or {}).get("served_by") == "client"
    return [field for field in _CARD_FIELDS if (field != "instructions" or not served_by_client) and not str(row.get(field) or "").strip()]


def _update_problem(instructions: str | None, append_instructions: str | None, config: dict[str, Any] | None) -> str | None:
    if instructions is not None and append_instructions is not None:
        return "pass `instructions` (replace) or `append_instructions` (add), not both"
    refused = _refused_config_keys(config)
    return _refusal(refused) if refused else None


async def _row_by_slug(client: LLMClient, slug: str) -> dict[str, Any] | None:
    return next((row for row in await client.list_mcp_server_rows(slug=slug) if row.get("slug") == slug), None)


async def _category_id(client: LLMClient, category: str) -> str | None:
    return next((str(c["id"]) for c in await client.list_mcp_categories() if category in {c.get("slug"), str(c.get("id"))}), None)


async def _inline_icon(client: LLMClient, server_id: str, icon_url: str, previous: str | None) -> str | None:
    try:
        await client.update_mcp_server(server_id, {"icon": icon_url})
        await client.fetch_mcp_server_icon(server_id)
    except _FAILURES as exc:
        with contextlib.suppress(*_FAILURES):
            await client.update_mcp_server(server_id, {"icon": previous})
        return f"the icon was not set ({_edit_error(exc)}): the gate inlines PNG or SVG up to 32 KB"
    return None


def _new_row_config(
    row_type: str,
    *,
    url: str | None,
    module: str | None,
    auth_type: str | None,
    api_key_header: str | None,
    api_key_bearer: bool,
    oauth: dict[str, Any] | None,
    config: dict[str, Any] | None,
) -> dict[str, Any] | str:
    if row_type not in _ROW_TYPES:
        return f"type must be one of {sorted(_ROW_TYPES)}"
    built = dict(config or {})
    if row_type == "builtin":
        if not url or auth_type not in _AUTH_TYPES:
            return "a builtin row needs `url` (the vendor's official MCP endpoint) and `auth_type` (oauth, api_key or none)"
        built.update(url=url, auth_type=auth_type)
    elif row_type == "handmade":
        if not module:
            return "a handmade row needs `module`, a name in the gate's MODULE_NAMES (its code is a gate PR first)"
        built["module"] = module
    elif not (built.get("base_url") and built.get("openapi")):
        return "a json row needs `config` with `base_url` and `openapi` (the spec of the vendor's REST API)"
    if api_key_header:
        built.update(api_key_header=api_key_header, api_key_bearer=api_key_bearer)
    if oauth:
        built["oauth"] = oauth
    return _refusal(refused) if (refused := _refused_config_keys(built)) else built


async def _row_changes(
    client: LLMClient,
    row: dict[str, Any],
    *,
    texts: dict[str, str | None],
    append_instructions: str | None,
    category: str | None,
    config: dict[str, Any] | None,
    translations: dict[str, Any] | None,
) -> dict[str, Any] | str:
    changes: dict[str, Any] = {key: value for key, value in texts.items() if value is not None}
    if append_instructions:
        changes["instructions"] = f"{(row.get('instructions') or '').rstrip()}\n\n{append_instructions.strip()}".strip()
    if translations:
        changes["translations"] = _merged(row.get("translations") or {}, translations)
    stored = row.get("config") or {}
    if config:
        changes["config"] = {k: v if k in _OPAQUE_CONFIG_KEYS else _merged(stored.get(k), v) for k, v in config.items()}
    effective = {key: value for key, value in {**stored, **changes.get("config", {})}.items() if value is not None}
    if problem := await _spec_problem(client, row, config, effective):
        return problem
    if category:
        if (category_id := await _category_id(client, category)) is None:
            return f"no category {category!r}: pick a slug from list_mcp_categories"
        changes["category_id"] = category_id
    if row.get("enabled") and (blank := _missing_card({**row, **changes, "config": effective})):
        return f"refused: the enabled row would lose {blank}, which every org's tile and agent read"
    return changes


async def _spec_problem(client: LLMClient, row: dict[str, Any], config: dict[str, Any] | None, effective: dict[str, Any]) -> str | None:
    if row.get("type") != "json" or not (config or {}).keys() & {"openapi", "base_url"}:
        return None
    checked = await client.validate_mcp_server_config(effective)
    return None if checked.get("ok") else f"the spec does not build: {checked.get('error')}"


@mcp.tool()
async def get_mcp_server(slug: str) -> dict[str, Any]:
    """Free. One catalogue row as the gate stores it: config included, secrets masked, the icon as ``has_icon``.

    A json row's OpenAPI spec is summarized as its title and route count.

    Args:
        slug: the row's slug (``list_mcp_servers`` lists them).

    Returns:
        The row, or ``{"error": ...}``. Needs an **mcp_edit** key.
    """
    try:
        async with _client() as client:
            row = await _row_by_slug(client, slug)
    except _FAILURES as exc:
        return {"error": _edit_error(exc)}
    return _row_view(row) if row else {"error": f"no MCP server with slug {slug!r}"}


@mcp.tool()
async def list_mcp_categories() -> list[dict[str, Any]]:
    """Free. The shelves a catalogue row sits on: pass a ``slug`` as ``category`` when creating or updating a row.

    Returns:
        Rows ``{slug, name, id}`` in shelf order. Needs an **mcp_edit** key.
    """
    try:
        async with _client() as client:
            categories = await client.list_mcp_categories()
    except _FAILURES as exc:
        return [{"error": _edit_error(exc)}]
    ordered = sorted(categories, key=lambda c: c.get("sort_order") or 0)
    return [{"slug": c.get("slug"), "name": c.get("name"), "id": c.get("id")} for c in ordered]


@mcp.tool()
async def mcp_server_tools(slug: str) -> dict[str, Any]:
    """Free. What the gate lists for a row, built the way the pod mounts it: probe a row before enabling it.

    A row whose members connect their own account (oauth, api_key) or that runs on Delos's key answers
    ``Upstream HTTP 401`` here: the admin builds the listing with the row's stored credential, so that 401 is
    expected. ``Name or service not known`` or a 404 means the URL is wrong.

    Args:
        slug: the row's slug.

    Returns:
        ``{count, tools: [{name, description}]}`` or ``{"error": ...}``. Needs an **mcp_edit** key.
    """
    try:
        async with _client() as client:
            row = await _row_by_slug(client, slug)
            if row is None:
                return {"error": f"no MCP server with slug {slug!r}"}
            tools = await client.mcp_server_tools(str(row["id"]))
    except _FAILURES as exc:
        return {"error": _edit_error(exc)}
    listed = [{"name": t.get("name"), "description": (t.get("description") or "").split("\n")[0][:160]} for t in tools]
    return {"count": len(listed), "tools": listed}


@mcp.tool()
async def mcp_server_revisions(slug: str, limit: int = 10) -> list[dict[str, Any]]:
    """Free. Who changed which fields of a row, newest first: an email for the gate admin, a key name for a script.

    Args:
        slug: the row's slug.
        limit: how many revisions to return.

    Returns:
        Rows ``{at, action, actor, changed}``. Needs an **mcp_edit** key.
    """
    try:
        async with _client() as client:
            row = await _row_by_slug(client, slug)
            if row is None:
                return [{"error": f"no MCP server with slug {slug!r}"}]
            revisions = await client.mcp_server_revisions(str(row["id"]))
    except _FAILURES as exc:
        return [{"error": _edit_error(exc)}]
    return [
        {"at": r.get("created_at"), "action": r.get("action"), "actor": r.get("actor"), "changed": r.get("changed")}
        for r in revisions[:limit]
    ]


@mcp.tool()
async def create_mcp_server(
    slug: str,
    name: str,
    type: str,  # noqa: A002 - the gate's own field name, part of the contract the agent sees
    description: str,
    instructions: str,
    category: str,
    *,
    url: str | None = None,
    module: str | None = None,
    auth_type: str | None = None,
    api_key_header: str | None = None,
    api_key_bearer: bool = False,
    oauth: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    icon_url: str | None = None,
) -> dict[str, Any]:
    """Mutates the catalogue. Add a connector row, always DISABLED: probe it with ``mcp_server_tools``, then ``enable_mcp_server``.

    Only the vendor's own official MCP server (from its developer docs), never a community one; no official
    server means a handmade module (a gate PR first). The slug is the cosmos service name hyphenated
    (``google_maps`` → ``google-maps``). Delos keys, secrets, headers and what reaches every worker are set in
    the gate admin, not here.

    Args:
        slug: kebab-case, the cosmos service name hyphenated.
        name: the vendor's product name.
        type: builtin (vendor-hosted MCP), handmade (gate module) or json (REST API from an OpenAPI spec).
        description: one or two sentences written for members; cosmos also hands it to the model.
        instructions: for the agent: what the tools are for, ids to reuse, pitfalls, call order.
        category: a shelf slug from ``list_mcp_categories``.
        url: builtin: the official MCP endpoint.
        module: handmade: the module name in the gate's MODULE_NAMES.
        auth_type: builtin: oauth, api_key or none (what a caller forwards).
        api_key_header: api_key rows: the header the key goes in (``X-API-Key``).
        api_key_bearer: api_key rows: send ``Bearer <key>`` in that header.
        oauth: oauth hints the vendor's discovery cannot give (``dcr``, ``scope``, ``authorize_url``…).
        config: json rows: ``base_url`` and ``openapi``; other config keys to set.
        icon_url: an https URL of the vendor's logo (PNG or SVG, up to 32 KB), which the gate downloads and inlines.

    Returns:
        ``{created, id, enabled: false}`` (plus ``icon_error`` when only the logo failed) or ``{"error": ...}``.
        Needs an **mcp_edit** key.
    """
    built = _new_row_config(
        type,
        url=url,
        module=module,
        auth_type=auth_type,
        api_key_header=api_key_header,
        api_key_bearer=api_key_bearer,
        oauth=oauth,
        config=config,
    )
    if isinstance(built, str):
        return {"error": built}
    try:
        async with _client() as client:
            category_id = await _category_id(client, category)
            if category_id is None:
                return {"error": f"no category {category!r}: pick a slug from list_mcp_categories"}
            if type == "json" and not (checked := await client.validate_mcp_server_config(built)).get("ok"):
                return {"error": f"the spec does not build: {checked.get('error')}"}
            row = await client.create_mcp_server(
                {
                    "slug": slug,
                    "name": name,
                    "type": type,
                    "enabled": False,
                    "seamless": False,
                    "config": built,
                    "description": description,
                    "instructions": instructions,
                    "category_id": category_id,
                }
            )
            icon_error = await _inline_icon(client, str(row["id"]), icon_url, None) if icon_url else None
    except _FAILURES as exc:
        return {"error": _edit_error(exc)}
    created = {"created": row.get("slug"), "id": row.get("id"), "enabled": False, "next": "mcp_server_tools, then enable_mcp_server"}
    return {**created, "icon_error": icon_error} if icon_error else created


@mcp.tool()
async def update_mcp_server(
    slug: str,
    *,
    name: str | None = None,
    description: str | None = None,
    instructions: str | None = None,
    append_instructions: str | None = None,
    category: str | None = None,
    config: dict[str, Any] | None = None,
    translations: dict[str, Any] | None = None,
    icon_url: str | None = None,
) -> dict[str, Any]:
    """Mutates the catalogue. Change a row's texts, shelf, icon or config; live for every org within minutes.

    ``config`` and ``translations`` are merged into the stored ones, nested objects (``oauth``) included: send
    only what changes, a key set to null is dropped. ``append_instructions`` adds a paragraph after the current
    instructions. An enabled row never loses its icon, shelf, description or instructions. Delos keys, secrets,
    headers and what reaches every worker (``delos_key_for``, ``auto_connect_all``, ``suggested_for``) are
    refused: they belong to the gate admin.

    Args:
        slug: the row's slug.
        name: the product name.
        description: the members' description.
        instructions: the full new instructions (replaces them).
        append_instructions: a paragraph added after the current instructions.
        category: a shelf slug from ``list_mcp_categories``.
        config: config keys to set or (null) drop.
        translations: ``{locale: {description, card_line, card_hint, agent_hint}}``, merged per locale.
        icon_url: an https URL of the vendor's logo (PNG or SVG, up to 32 KB), which the gate downloads and inlines.

    Returns:
        ``{updated, changed}`` (plus ``icon_error`` when only the logo failed) or ``{"error": ...}``.
        Needs an **mcp_edit** key.
    """
    if problem := _update_problem(instructions, append_instructions, config):
        return {"error": problem}
    try:
        async with _client() as client:
            row = await _row_by_slug(client, slug)
            if row is None:
                return {"error": f"no MCP server with slug {slug!r}"}
            changes = await _row_changes(
                client,
                row,
                texts={"name": name, "description": description, "instructions": instructions},
                append_instructions=append_instructions,
                category=category,
                config=config,
                translations=translations,
            )
            if isinstance(changes, str):
                return {"error": changes}
            if not changes and not icon_url:
                return {"error": "nothing to change"}
            if changes:
                await client.update_mcp_server(str(row["id"]), changes)
            icon_error = await _inline_icon(client, str(row["id"]), icon_url, row.get("icon")) if icon_url else None
    except _FAILURES as exc:
        return {"error": _edit_error(exc)}
    updated = {"updated": slug, "changed": sorted([*changes, *(["icon"] if icon_url and not icon_error else [])]), "live": _LIVE_DELAY}
    return {**updated, "icon_error": icon_error} if icon_error else updated


async def _set_enabled(slug: str, *, enabled: bool) -> dict[str, Any]:
    try:
        async with _client() as client:
            row = await _row_by_slug(client, slug)
            if row is None:
                return {"error": f"no MCP server with slug {slug!r}"}
            if enabled and (missing := _missing_card(row)):
                return {"error": f"cannot enable {slug}: missing {missing} (the gate's CI refuses such a row)"}
            await client.update_mcp_server(str(row["id"]), {"enabled": enabled})
    except _FAILURES as exc:
        return {"error": _edit_error(exc)}
    return {"slug": slug, "enabled": enabled, "live": _LIVE_DELAY}


@mcp.tool()
async def enable_mcp_server(slug: str) -> dict[str, Any]:
    """Mutates the catalogue. Switch a row on for every org: refused while it lacks an icon, shelf, description or instructions.

    Probe it with ``mcp_server_tools`` first. A handmade row's module must already be released on the gate.

    Args:
        slug: the row's slug.

    Returns:
        ``{slug, enabled}`` or ``{"error": ...}``. Needs an **mcp_edit** key.
    """
    return await _set_enabled(slug, enabled=True)


@mcp.tool()
async def disable_mcp_server(slug: str) -> dict[str, Any]:
    """Mutates the catalogue. Switch a row off for every org; its usage history and the cosmos rows pointing at it are kept.

    Prefer it to deleting a row, which this server cannot do.

    Args:
        slug: the row's slug.

    Returns:
        ``{slug, enabled}`` or ``{"error": ...}``. Needs an **mcp_edit** key.
    """
    return await _set_enabled(slug, enabled=False)


@mcp.tool()
async def mcp_usage(
    since: str | None = None,
    until: str | None = None,
    group: str = "server",
    servers: list[str] | None = None,
    tools: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Free. Per-MCP tool-call volume, error count and latency — the MCP counterpart of ``usage_stats``.

    ``group="server+tool"`` is the one that finds a looping connector: a partner rarely breaks
    as a whole, one of its tools does, and summing its tools together hides exactly that.

    Args:
        since: Duration (``24h``, ``7d``) or ISO timestamp. Omit for all-time.
        until: ISO timestamp upper bound. Omit for now.
        group: ``server`` (default) or ``server+tool``.
        servers: Server **slugs** to keep. An unknown slug is an error, not an empty result.
        tools: Tool names to keep.

    Returns:
        Rows ``{server, calls, errors, avg_latency_ms, last_seen}``, busiest first, plus
        ``tool`` when grouped by tool. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            return await client.mcp_usage_breakdown(since=since, until=until, group=group, servers=servers, tools=tools)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]


@mcp.tool()
async def mcp_usage_errors(
    since: str = "24h",
    until: str | None = None,
    servers: list[str] | None = None,
    tools: list[str] | None = None,
    kinds: list[str] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Free. MCP tool-call failures grouped by server, tool and kind, worst first — the counterpart of ``usage_errors``.

    Turns "8 errors on HubSpot" into "HubSpot, create_contact, tool_error, 8 times since
    Tuesday 14:00, last message: invalid_grant". ``kind`` separates a partner that never
    answered (``transport``) from one that answered with an error (``tool_error``) — null on
    calls logged before that distinction was recorded.

    Args:
        since: Duration (``24h``, ``7d``, ``90m``) or ISO timestamp. Max 90 days.
        until: ISO timestamp upper bound. Omit for now.
        servers: Server **slugs** to keep. An unknown slug is an error, not an empty result.
        tools: Tool names to keep.
        kinds: ``transport`` / ``tool_error``.
        limit: Maximum groups (they are sorted worst first).

    Returns:
        ``{window_from, window_to, total_failures, by_kind, groups}``; each group carries
        ``calls``, ``first_seen``/``last_seen``, a ``sample_detail`` message and a
        ``sample_log_id``. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            return await client.mcp_usage_errors(since=since, until=until, servers=servers, tools=tools, kinds=kinds, limit=limit)
    except LLMError as exc:
        return {"error": _dev_error(exc)}


@mcp.tool()
async def mcp_usage_samples(
    since: str = "24h",
    until: str | None = None,
    servers: list[str] | None = None,
    tools: list[str] | None = None,
    statuses: list[str] | None = None,
    kinds: list[str] | None = None,
    search: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Free. Individual MCP tool calls, newest first — the counterpart of ``usage_samples``.

    Where ``mcp_usage_errors`` groups, this shows the calls themselves: what was called, when,
    how long it took and what came back. Successes are included; pass ``statuses=["error"]``
    for failures alone.

    Args:
        since: Duration or ISO timestamp. Max 90 days.
        until: ISO timestamp upper bound. Omit for now.
        servers: Server **slugs** to keep. An unknown slug is an error, not an empty result.
        tools: Tool names to keep.
        statuses: ``ok`` / ``error``.
        kinds: ``transport`` / ``tool_error``.
        search: Substring the recorded detail must contain.
        limit: Maximum rows (max 200).

    Returns:
        Rows ``{id, at, server, tool, status, kind, latency_ms, detail}``. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            return await client.mcp_usage_samples(
                since=since, until=until, servers=servers, tools=tools, statuses=statuses, kinds=kinds, search=search, limit=limit
            )
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]


@mcp.tool()
async def mcp_usage_timeseries(
    since: str = "24h",
    until: str | None = None,
    interval: str = "1h",
    servers: list[str] | None = None,
    tools: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Free. MCP calls, failures and latency per time bucket — the counterpart of ``usage_timeseries``.

    The tool for "did it start this morning or has it been broken for ten days" — which is the
    difference between a partner that changed its API and one nobody ever finished wiring up.

    Args:
        since: Duration or ISO timestamp. Max 90 days.
        until: ISO timestamp upper bound. Omit for now.
        interval: Bucket width — ``5m``, ``1h``, ``1d``. Window is capped at 500 buckets.
        servers: Server **slugs** to keep. An unknown slug is an error, not an empty result.
        tools: Tool names to keep.

    Returns:
        Rows ``{t, calls, errors, avg_latency_ms}``, oldest first. Needs a **dev** key.
    """
    try:
        async with _client() as client:
            return await client.mcp_usage_timeseries(since=since, until=until, interval=interval, servers=servers, tools=tools)
    except LLMError as exc:
        return [{"error": _dev_error(exc)}]


def main() -> None:
    """Run the MCP server over stdio (entry point for ``gate-llmax agent mcp``)."""
    mcp.run()


if __name__ == "__main__":
    main()
