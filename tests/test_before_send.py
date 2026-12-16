"""Before-send hooks: every chat path hands them the typed request, sends what they return and marks the POST."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from gate_llmax import BEFORE_SEND_EXTENSION, LLMClient
from gate_llmax.models.request import LLMRequest

BASE_URL = "http://gate.test"


def answer(model: str = "m") -> dict[str, Any]:
    return {"raw_text": "pong", "model": model, "status": "SUCCESS", "usage": {"model": model, "input_tokens": 3}}


def sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


class Gate:
    """Records the body and the before-send mark of every chat POST."""

    def __init__(self) -> None:
        """Start empty."""
        self.bodies: list[dict[str, Any]] = []
        self.marked: list[bool] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record, then answer the way the request's target expects."""
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        body = json.loads(request.content)
        self.bodies.append(body)
        self.marked.append(bool(request.extensions.get(BEFORE_SEND_EXTENSION)))
        if body["target"]["kind"] == "parallel":
            return httpx.Response(200, json=[answer(model) for model in body["target"]["models"]])
        if body["stream"]:
            frames = sse({"text": "pong"}) + sse({"text": "", "is_done": True, "finish_reason": "stop"}) + b"data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=frames)
        return httpx.Response(200, json=answer())


def make_client(gate: Gate) -> LLMClient:
    http = httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(gate))
    return LLMClient(api_key="k", base_url=BASE_URL, httpx_aclient=http)


async def to_sigma(request: LLMRequest) -> LLMRequest:
    request.plan = "sigma"
    return request


async def test_every_chat_path_sends_what_the_hooks_return() -> None:
    gate = Gate()
    seen: list[str] = []

    async def record(request: LLMRequest) -> LLMRequest:
        seen.append(request.target.kind)
        return request.model_copy(update={"no_fallback": True})

    client = make_client(gate).with_before_send(to_sigma, record)
    await client.request(prompt="ping", operation="t").call("m")
    assert [c.text async for c in client.request(prompt="ping", operation="t").call_stream("m")] == ["pong", ""]
    await client.request(prompt="ping", operation="t").batch_multicall(["a", "b"])

    assert seen == ["single", "single", "parallel"]
    assert all(body["plan"] == "sigma" and body["no_fallback"] for body in gate.bodies)
    assert gate.marked == [True, True, True]


async def test_without_hooks_nothing_is_marked_and_views_do_not_leak_them() -> None:
    gate = Gate()
    base = make_client(gate)
    hooked = base.with_before_send(to_sigma)
    await base.request(prompt="ping", operation="t").call("m")
    await hooked.prefix_operation("p").request(prompt="ping", operation="t").call("m")
    assert gate.marked == [False, True]
    assert [body["plan"] for body in gate.bodies] == [None, "sigma"]


async def test_a_refusing_hook_sends_nothing() -> None:
    gate = Gate()

    async def refuse(_request: LLMRequest) -> LLMRequest:
        msg = "denied"
        raise PermissionError(msg)

    client = make_client(gate).with_before_send(refuse)
    with pytest.raises(PermissionError):
        await client.request(prompt="ping", operation="t").call("m")
    with pytest.raises(PermissionError):
        [c async for c in client.request(prompt="ping", operation="t").call_stream("m")]
    assert gate.bodies == []
