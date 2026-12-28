"""LLMClient – main entry point for the Gate Python SDK."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import logging
import time
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, overload
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel

from gate_llmax.byok import BYOK_PLAN_HEADER, byok_plan_hook
from gate_llmax.ids import CALL_ID_HEADER, new_call_id
from gate_llmax.metering import UNSENT_TIMEOUTS, ImagePrice, ListPrice, MeteredStream, PriceCache, StreamMeter
from gate_llmax.models.audio import AudioRequest, AudioResponse
from gate_llmax.models.audio_gen import AudioGenMode, AudioGenRequest, AudioGenResponse, AudioMode, DialogueTurn
from gate_llmax.models.audio_isolation import AudioIsolationRequest, AudioIsolationResponse
from gate_llmax.models.byok import ByokPlan
from gate_llmax.models.config import (
    ExtraAttributeName,
    FallbackHealthRow,
    ModelInfo,
    ModelPlanRow,
    PlanInfo,
    ResolveResponse,
    plan_in_region,
)
from gate_llmax.models.decision import DecisionQuestion, DecisionRequest, DecisionResponse
from gate_llmax.models.dubbing import DubbingRequest, DubbingResponse
from gate_llmax.models.embed import EmbedRequest, EmbedResponse
from gate_llmax.models.images import AspectRatio, ImageData, ImageQuality, ImageRequest, ImageResponse, ImageSize
from gate_llmax.models.messages import Message, MessageRole, TextMessage
from gate_llmax.models.moderation import ModerationRequest, ModerationResponse
from gate_llmax.models.ocr import OCRDocument, OCRRequest, OCRResponse
from gate_llmax.models.realtime import RealtimeEndpoint, RealtimeSessionConfig
from gate_llmax.models.request import LLMRequest, RequestSpecifics, ResolveRequest, ZoneSelection
from gate_llmax.models.response import (
    ContentFilter,
    LLMCallRecord,
    LLMResponse,
    MulticallStreamFrame,
    RawUsage,
    StreamChunk,
    VisionLLMResponse,
)
from gate_llmax.models.responses import ResponsesRequest, ResponsesResponse
from gate_llmax.models.speech_to_speech import SpeechToSpeechRequest, SpeechToSpeechResponse
from gate_llmax.models.tts import TTSFormat, TTSRequest, TTSResponse
from gate_llmax.models.usage import (
    ApiKeyName,
    DeploymentInfo,
    ErrorReport,
    ErrorSample,
    LatencyRow,
    RedirectReport,
    StatsRow,
    StoredPayload,
    TimeseriesPoint,
    UsageSample,
)
from gate_llmax.models.video import (
    MediaInput,
    SegmentPoint,
    VideoAspectRatio,
    VideoDuration,
    VideoRequest,
    VideoResolution,
    VideoResponse,
    VideoSource,
)
from gate_llmax.models.vision import VisionOCRRequest
from gate_llmax.ratelimit import RateLimit, RateLimiter
from gate_llmax.types import JsonDict, JsonValue, ReasoningEffort

from .exceptions import (
    LLMAuthError,
    LLMCapabilityError,
    LLMConnectionError,
    LLMContentFilterError,
    LLMContextOverflowError,
    LLMError,
    LLMEscapeHatchWarning,
    LLMModelNotFoundError,
    LLMServerError,
    LLMTimeoutError,
)
from .request import (
    AudioGenRequestBuilder,
    BudgetCheck,
    DirectRequestBuilder,
    ImageRequestBuilder,
    OnUsage,
    RequestBuilder,
    TTSRequestBuilder,
    UsageCallback,
    VideoRequestBuilder,
)
from .streaming import StreamResponse

if TYPE_CHECKING:
    from .realtime_client import RealtimeConnection

# Outermost rung of the timeout ladder: strictly above Gate's own ceiling, so the gateway fires first.
GATE_MODEL_BUDGET = 600.0  # models.timeout — what Gate hands ONE upstream attempt
GATE_WATCHDOG_MARGIN = 30.0  # Gate's watchdog sits this far above that budget
CLIENT_MARGIN = 30.0
GATEWAY_MAX_BUDGET = GATE_MODEL_BUDGET + GATE_WATCHDOG_MARGIN  # Gate's ceiling for one attempt
GATE_MAX_TRIES = 3  # models.max_tries — Gate re-runs the whole budget on the next deployment
MEDIA_MAX_TRIES = 6  # audio and dubbing rotate further than chat does


def client_ceiling(timeout: float | None = None, max_tries: int | None = None, *, tries: int = GATE_MAX_TRIES) -> float:
    """Seconds to wait for one call: Gate's own worst case for it (per-attempt budget × retries), plus a margin."""
    attempt = (timeout if timeout is not None else GATE_MODEL_BUDGET) + GATE_WATCHDOG_MARGIN
    return attempt * (max_tries if max_tries is not None else tries) + CLIENT_MARGIN


def request_ceiling(request: object, *, tries: int = GATE_MAX_TRIES) -> float:
    """The ceiling for one request, honouring the ``timeout`` / ``max_tries`` overrides it carries."""
    return client_ceiling(getattr(request, "timeout", None), getattr(request, "max_tries", None), tries=tries)


DEFAULT_TIMEOUT = client_ceiling()  # a buffered call may sit behind Gate's whole retry ladder
MEDIA_CLIENT_TIMEOUT = client_ceiling(tries=MEDIA_MAX_TRIES)  # video/dubbing/tts: Gate polls the job to the end
VERIFY_CLIENT_TIMEOUT = 900.0  # a capability verification is dozens of live probes per endpoint

CONNECT_TIMEOUT = 10.0
POOL_TIMEOUT = 10.0
# The SSE read budget is the gap between frames, not the whole stream; only the first frame waits on the retry ladder.
STREAM_READ_TIMEOUT = DEFAULT_TIMEOUT
STREAM_FRAME_GAP = GATEWAY_MAX_BUDGET + CLIENT_MARGIN  # once frames flow, above Gate's own per-chunk watchdog
STREAM_MAX_RETRIES = 2  # resume attempts after a severed connection
STREAM_RETRY_BACKOFF = 0.5
CATALOG_CACHE_TTL = 300.0  # how long model_attributes() reuses a /v1/models snapshot before re-fetching
PRICE_FETCH_TIMEOUT = 10.0  # one list-price lookup; exits stop waiting for it long before (metering.PRICE_WAIT)
# finish_reason when a drop could not be resumed: the answer above it is partial.
STREAM_INTERRUPTED = "interrupted"
# httpx request extension set on a chat POST whose LLMRequest went through the client's before-send hooks:
# a transport under the client can tell such a request was already handled, without reading its body.
BEFORE_SEND_EXTENSION = "gate_llmax.before_send"

type BeforeSend = Callable[[LLMRequest], Awaitable[LLMRequest]]

# Timeouts and connect failures are handled separately, by their own exceptions.
TRANSIENT_STREAM_ERRORS = (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)

logger = logging.getLogger(__name__)


def _model_attribute(info: ModelInfo | None, name: str) -> Any:
    """One attribute off a ``ModelInfo`` — a declared field first, else ``extra_attributes``; ``None`` if absent."""
    if info is None:
        return None
    if name in type(info).model_fields:
        return getattr(info, name)
    return info.extra_attributes.get(name)


class LLMClient:
    """HTTP client for the Gate gateway; use `.request(...).call(model)` and variants."""

    _api_key: str
    _base_url: str
    _timeout: float
    _cache_call: bool | None
    _cache_ttl: int | None
    _default_temperature: float | None
    _usage_callbacks: list[UsageCallback]
    _budget: BudgetCheck | None
    _default_zone_selection: ZoneSelection | None
    _default_hosting_providers: list[str] | None
    _default_plan: str | None
    _byok_plan: ByokPlan | None
    _seed_routing_token: str | None
    _operation_prefix: str
    _derived_from: LLMClient | None
    _http: httpx.AsyncClient
    _stream_timeout: httpx.Timeout
    _stream_frame_gap: float
    _stream_first_frame: float
    _owns_http: bool
    _catalog_box: dict[str, Any]
    _prices: PriceCache

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = DEFAULT_TIMEOUT,
        stream_read_timeout: float = STREAM_READ_TIMEOUT,
        stream_frame_gap: float = STREAM_FRAME_GAP,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
        temperature: float | None = None,
        usage_callback: UsageCallback | None = None,
        budget: BudgetCheck | None = None,
        default_zone_selection: ZoneSelection | None = None,
        default_hosting_providers: list[str] | None = None,
        default_plan: str | None = None,
        byok_plan: ByokPlan | None = None,
        seed_routing: object | None = None,
        rate_limit: RateLimit | None = None,
        httpx_aclient: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize the client with API key and base URL.

        Args:
            api_key: Gate API key sent as ``X-Gate-Key`` on every request.
            base_url: Base URL of the Gate gateway (trailing slash stripped).
            timeout: Default buffered-call ceiling in seconds, applied per request even when
                ``httpx_aclient`` is shared, so a pool default can never silently shorten it. A
                request carrying its own ``timeout`` / ``max_tries`` derives its ceiling from those
                instead; media calls always do, since Gate waits out the whole job for them.
            stream_read_timeout: How long to wait for the FIRST SSE frame, which sits behind
                Gate's whole retry ladder.
            stream_frame_gap: Max gap between two SSE frames once the stream has started.
            cache_call: Default response-cache switch applied to every call. ``None`` (the
                default) defers to the API key's server-side ``response_caching`` default;
                ``True`` / ``False`` force caching on / off. Per-call arguments override it.
            cache_ttl: Default response-cache lifetime in seconds applied to every call when
                caching is active. ``None`` (the default) uses the gateway default (600s).
                Sets the lifetime only — caching is enabled by ``cache_call``. Per-call
                arguments override this default.
            temperature: Default sampling temperature seeded onto every ``.request(...)`` /
                ``.simple_request(...)`` call whose ``specifics`` does not set one. ``None`` (the
                default) leaves the provider default in place; bind e.g. ``0.0`` here once for
                deterministic output instead of repeating it per call. A per-call ``specifics``
                with an explicit ``temperature`` always wins.
            usage_callback: Default ``RawUsage`` counter applied to every call (builders and
                direct methods). Bind a user/org here once — e.g. a credit-deduction coroutine —
                instead of repeating ``.usage_callback(...)`` per request. Per-call
                ``.usage_callback(...)`` adds to (does not replace) this default.
            budget: Default pre-call gate applied to every call; a ``False`` result raises
                ``LLMBudgetError`` before dispatch. Per-call ``.budget(...)`` overrides it.
            default_zone_selection: Default zone filter for every ``.request(...)`` call
                (chat routing only); per-call ``.zone(...)`` overrides it.
            default_hosting_providers: Default hosting-provider allow-list for every
                ``.request(...)`` call (slugs, e.g. ``["azure", "aws-bedrock"]``; a canonical
                slug also admits its tier variants — ``azure`` includes ``azure-cheap``);
                per-call ``.hosting(...)`` overrides it. ``None`` applies no filter.
            default_plan: Default plan — a named hosting-provider preset (e.g. ``"omicron"``) —
                applied to every ``.request(...)`` call; resolves to the plan's hosting providers
                server-side, and an explicit ``.hosting(...)`` wins. ``"base@us"`` (see ``plan_in_region``)
                routes only in that region when the plan is region-specifiable. ``None`` = no plan.
            byok_plan: Optional ``ByokPlan`` bound to every request as the ``X-Gate-Byok-Plan``
                header, so Gate serves the plan's models and group→model table on the caller's own
                endpoint and (per its ``cover_missing`` / ``cover_failure`` flags) falls back to
                managed models. The single BYOK entry point — set it once and call normally.
            seed_routing: Default deterministic-routing seed (e.g. ``(org_id, user_id)``) pinning a
                principal's calls to one deployment; per-call ``seed_routing=`` overrides it.
            rate_limit: Optional client-side throttle (concurrency / requests-per-min / tokens-per-min)
                applied to every chat call — replaces wrapping the client in a rate-limited subclass.
            httpx_aclient: Optional shared async HTTP client.  When provided the
                caller owns its lifecycle and ``close()`` will not close it.
                Useful to share a single connection pool across many ``LLMClient``
                instances and avoid the memory-leak behaviour of repeatedly
                creating/destroying ``httpx.AsyncClient`` objects.
        """
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._cache_call = cache_call
        self._cache_ttl = cache_ttl
        self._default_temperature = temperature
        self._usage_callbacks = [usage_callback] if usage_callback is not None else []
        self._before_send: list[BeforeSend] = []
        self._total_usage = 0.0
        # Always present — an unset RateLimit is a no-op, so call paths need no None-check.
        self._limiter = RateLimiter(rate_limit or RateLimit())
        self._budget = budget
        self._default_zone_selection = default_zone_selection
        self._default_hosting_providers = default_hosting_providers
        self._default_plan = default_plan
        self._byok_plan = byok_plan
        self._seed_routing_token = seed_to_token(seed_routing)
        self._operation_prefix = ""
        self._derived_from = None
        self._owns_http = httpx_aclient is None
        self._http = httpx_aclient or httpx.AsyncClient(
            base_url=self._base_url,
            headers={"X-Gate-Key": self._api_key},
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT, pool=POOL_TIMEOUT),
        )
        if byok_plan is not None:
            self._http.event_hooks.setdefault("request", []).append(byok_plan_hook(byok_plan))
        self._stream_timeout = httpx.Timeout(
            stream_read_timeout,
            connect=CONNECT_TIMEOUT,
            write=timeout,
            pool=POOL_TIMEOUT,
        )
        self._stream_frame_gap = stream_frame_gap
        self._stream_first_frame = stream_read_timeout
        # Shared so copy.copy views reuse one cached catalog snapshot.
        self._catalog_box = {"by_name": None, "at": 0.0}
        # List prices for estimates, shared with every view the same way.
        self._prices = PriceCache()

    def clear_usage_callbacks(self) -> None:
        """Drop all usage callbacks so subsequent calls on this client are unbilled / untracked.

        Useful for free-model endpoints: build the client, then disable its billing hook.
        """
        self._usage_callbacks.clear()

    def add_usage_callback(self, *callbacks: UsageCallback) -> None:
        """Register extra ``RawUsage`` callbacks fired after every billed call on this client.

        Runtime equivalent of the constructor's ``usage_callback`` — append a hook (e.g. a per-task
        cost capture) without rebuilding the client. Pair with ``clear_usage_callbacks()`` to reset.
        """
        self._usage_callbacks.extend(callbacks)

    def get_usage_callbacks(self) -> list[UsageCallback]:
        """Return a shallow copy of the registered client-level usage callbacks (for inspection)."""
        return list(self._usage_callbacks)

    def get_plan(self) -> str | None:
        """This client's default plan (constructor ``default_plan``); ``None`` when unset."""
        return self._default_plan

    def get_hosting_providers(self) -> list[str] | None:
        """This client's default hosting-provider allow-list (constructor ``default_hosting_providers``)."""
        return list(self._default_hosting_providers) if self._default_hosting_providers is not None else None

    def prefix_operation(self, prefix: str) -> Self:
        """Return a view of this client that reports operations as ``"<prefix>/<operation>"``.

        Prefixes accumulate, the call's own operation staying last:
        ``client.prefix_operation("scribe").prefix_operation("tables").embed(operation="index")``
        reports ``"scribe/tables/index"``. An empty prefix returns the client unchanged.
        """
        segment = prefix.strip("/")
        if not segment:
            return self
        view = self._view()
        view._operation_prefix = f"{self._operation_prefix}/{segment}" if self._operation_prefix else segment  # noqa: SLF001
        return view

    def set_seeding(self, seed_routing: object | None) -> Self:
        """Return a view of this client pinned to *seed_routing* for deterministic routing.

        Lets a caller that already holds a client add the seed rather than rebuild
        one — e.g. a conversation pinning its turns to a single deployment to keep
        the upstream prompt cache warm. ``None`` returns the client unchanged.
        """
        if seed_routing is None:
            return self
        view = self._view()
        view._seed_routing_token = seed_to_token(seed_routing)  # noqa: SLF001
        return view

    def set_plan(self, plan: str | None, extra_providers: list[str] | None = None, *, region: str | None = None) -> Self:
        """Return a view bound to *plan* (in *region* when given), widening routing with *extra_providers* when given (else kept)."""
        view = self._view()
        view._default_plan = plan_in_region(plan, region) if plan else plan  # noqa: SLF001
        if extra_providers is not None:
            view._default_hosting_providers = list(extra_providers)  # noqa: SLF001
        return view

    def with_usage_callback(self, *callbacks: UsageCallback) -> Self:
        """Return a view of this client that also fires ``callbacks`` after every billed call.

        Lets one client serve many principals: bind a per-user billing hook to a view instead of
        rebuilding the client, or of mutating it with ``add_usage_callback`` — which would leak that
        hook to every other caller sharing the instance.
        """
        view = self._view()
        view._usage_callbacks = [*self._usage_callbacks, *callbacks]  # noqa: SLF001
        return view

    def with_before_send(self, *hooks: BeforeSend) -> Self:
        """Return a view of this client that passes every chat request through ``hooks`` just before it is sent.

        Each hook receives the typed ``LLMRequest`` and returns the one to send (the same object or a
        ``model_copy``), in order, on every chat path: buffered, streamed (once, before the first leg:
        resumed legs reuse its result) and parallel. It is where a caller decides on the request it
        already holds in Python — plan, target, fallback — instead of parsing the serialized body back
        in a transport. A hook's exception reaches the caller and nothing is sent. Every POST it saw
        carries the ``BEFORE_SEND_EXTENSION`` httpx extension.
        """
        view = self._view()
        view._before_send = [*self._before_send, *hooks]  # noqa: SLF001
        return view

    async def _before_sending(self, request: LLMRequest) -> tuple[LLMRequest, dict[str, Any] | None]:
        """``request`` through the before-send hooks, and the httpx extensions marking it as such (``None`` without hooks)."""
        if not self._before_send:
            return request, None
        for hook in self._before_send:
            request = await hook(request)
        return request, {BEFORE_SEND_EXTENSION: True}

    def _view(self) -> Self:
        """A copy sharing the connection pool and rate limiter, for the ``prefix_*`` / ``with_*`` builders."""
        view = copy.copy(self)
        # ``_owns_http`` is dropped: the pool belongs to whoever built it, so closing a view
        # must not close it for everyone else sharing the original.
        vars(view).update(
            _usage_callbacks=list(self._usage_callbacks),
            _before_send=list(self._before_send),
            _total_usage=0.0,
            _derived_from=self,
            _owns_http=False,
        )
        return view

    def _resolve_operation(self, operation: str) -> str:
        """Qualify a call's operation tag with the client's accumulated prefix."""
        if not self._operation_prefix:
            return operation
        return f"{self._operation_prefix}/{operation}" if operation else self._operation_prefix

    @property
    def total_usage(self) -> float:
        """Accumulated USD cost of every billed call on this client (the end-of-run total).

        Each completed call adds its ``RawUsage.total_cost``; calls made with ``disable_usage=True``
        are excluded, and so are estimates (``RawUsage.estimated``): a cost Gate never reported
        is data on the usage callbacks, not part of what a run bills. Mirrors the in-process
        library's per-run accumulator: bill once at the end of a run with
        ``min(client.total_usage, cap)`` instead of per call. Call ``reset_total_usage()`` to start
        a fresh window (not needed for a per-run client, which starts at ``0.0``).
        """
        return self._total_usage

    def reset_total_usage(self) -> None:
        """Reset the accumulated ``total_usage`` to ``0.0`` to start a new accounting window."""
        self._total_usage = 0.0

    def _record_usage(self, usage: RawUsage) -> None:
        """Add one call's cost to ``total_usage`` — invoked by every builder's usage fire.

        A view also credits the client it came from, so the original's ``total_usage`` stays the
        total of everything sent through it.
        """
        if not usage.estimated:
            self._total_usage += usage.total_cost
        if self._derived_from is not None:
            self._derived_from._record_usage(usage)  # noqa: SLF001

    def _resolve_cache_call(self, override: bool | None) -> bool | None:
        """Per-call ``cache_call`` wins when provided; else the client default (``None`` = the key's)."""
        return self._cache_call if override is None else override

    def _resolve_cache_ttl(self, override: int | None) -> int | None:
        """Per-call ``cache_ttl`` wins when provided; else the client default (``None`` = the gateway's)."""
        return self._cache_ttl if override is None else override

    def request(
        self,
        system_prompt: str | list[JsonDict] = "",
        messages: list[Message] | None = None,
        prompt: str | None = None,
        images: list[str] | None = None,
        images_alternative: str | None = None,
        specifics: RequestSpecifics | None = None,
        timeout: int | None = None,
        max_tries: int | None = None,
        on_usage: OnUsage | None = None,
        *,
        operation: str,
        seed_routing: object | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> RequestBuilder[LLMResponse]:
        """Build a request builder with the given parameters.

        Args:
            system_prompt: Optional system prompt.
            messages: Conversation history (mutually exclusive with ``prompt``).
            prompt: Shorthand for a single user turn; builds one ``Message.user(prompt)``.
            images: Base64-encoded images to attach to the last user message.
            images_alternative: Text the gateway substitutes for ``images`` when the
                target model lacks image support. Set when fanning out across mixed
                rosters so non-multimodal models get a textual proxy instead of HTTP 422.
            specifics: Optional LLM parameters (temperature, tools, …).
            timeout: Per-request timeout in seconds; overrides the client default.
            max_tries: Retry budget; overrides the model default.
            on_usage: Async coroutine called with ``RawUsage`` after each completed
                request (non-streaming) or after the final chunk (streaming).
            operation: Caller-supplied usage tag, echoed onto every ``RawUsage`` and
                the server-side usage log row.
            seed_routing: Any JSON-serializable value (e.g. ``(org_id, user_id)``) for
                deterministic deployment pinning. Hashed client-side to an opaque
                token, so the raw value never reaches the gateway. Overrides the
                client-level ``seed_routing`` default when provided.
            cache_call: Whether to serve this call from the gateway response cache;
                overrides the client default. ``None`` inherits it (and, with no client
                default, defers to the API key's server-side ``response_caching``).
            cache_ttl: Per-call response-cache lifetime in seconds when caching is active;
                overrides the client default. ``None`` inherits it; caching itself is
                enabled by ``cache_call``.
        """
        routing_token = seed_to_token(seed_routing) if seed_routing is not None else self._seed_routing_token
        if prompt is not None and messages is not None:
            msg = "Pass either `prompt` or `messages`, not both."
            raise ValueError(msg)
        if prompt is not None:
            if messages is not None:
                msg = "Pass either `prompt` or `messages`, not both."
                raise ValueError(msg)
            resolved_messages = [Message.user(prompt)]
        else:
            resolved_messages = messages or []
        resolved_specifics = specifics or RequestSpecifics()
        if resolved_specifics.temperature is None and self._default_temperature is not None:
            resolved_specifics = resolved_specifics.model_copy(update={"temperature": self._default_temperature})
        return RequestBuilder[LLMResponse](
            client=self,
            system_prompt=system_prompt,
            messages=resolved_messages,
            images=images or [],
            images_alternative=images_alternative,
            specifics=resolved_specifics,
            timeout=timeout,
            max_tries=max_tries,
            on_usage=on_usage,
            zone_selection=self._default_zone_selection,
            hosting_providers=self._default_hosting_providers,
            plan=self._default_plan,
            operation=self._resolve_operation(operation),
            seed_routing=routing_token,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            usage_callbacks=list(self._usage_callbacks),
            budget_check=self._budget,
        )

    def simple_request(
        self,
        prompt: str | list[Message] = "",
        *,
        system_prompt: str | list[JsonDict] = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        operation: str,
        max_tries: int | None = None,
        timeout: int | None = None,
        seed_routing: object | None = None,
        specifics: RequestSpecifics | None = None,
    ) -> RequestBuilder[LLMResponse]:
        """Terse ``.request(...)`` for the common case: flat tuning kwargs instead of a ``RequestSpecifics``.

        Returns a normal ``RequestBuilder`` — the model goes on the shared terminal (``.call`` /
        ``.call_prefer`` / ``.call_best``) and every fluent method still chains. ``prompt`` is a string
        (one user turn) or a ``Message`` list; pass ``specifics`` for non-tuning fields. For JSON, chain
        ``.cast_json()`` / ``.cast(T)``.
        """
        overrides = {
            k: v
            for k, v in {"temperature": temperature, "max_tokens": max_tokens, "top_p": top_p, "reasoning_effort": reasoning_effort}.items()
            if v is not None
        }
        return self.request(
            system_prompt=system_prompt,
            messages=prompt if isinstance(prompt, list) else None,
            prompt=prompt if isinstance(prompt, str) else None,
            specifics=(specifics or RequestSpecifics()).model_copy(update=overrides),
            operation=operation,
            max_tries=max_tries,
            timeout=timeout,
            seed_routing=seed_routing,
        )

    def _direct_builder[T: LLMCallRecord](
        self,
        request: BaseModel,
        path: str,
        label: str,
        response_type: type[T],
        *,
        client_timeout: float | None = None,
    ) -> DirectRequestBuilder[T]:
        """Build a `DirectRequestBuilder` seeded with the client-level usage/budget defaults."""
        return DirectRequestBuilder(
            client=self,
            request=request,
            path=path,
            label=label,
            response_type=response_type,
            client_timeout=client_timeout,
            usage_callbacks=list(self._usage_callbacks),
            budget_check=self._budget,
        )

    def embed(
        self,
        input: str | list[str],  # noqa: A002
        *,
        operation: str,
        max_tries: int | None = None,
        timeout: int | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> DirectRequestBuilder[EmbedResponse]:
        """Fluent builder for embeddings; ``.call(model)`` sends it.

        ``input`` is one or more strings to embed. ``operation`` tags the usage row.
        ``cache_call`` / ``cache_ttl`` / ``max_tries`` / ``timeout`` default to the client's.
        """
        request = EmbedRequest(
            model="",
            input=input,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/embeddings", "Embedding", EmbedResponse)

    def decision(
        self,
        state: str | JsonDict | list[JsonValue],
        *,
        questions: dict[str, DecisionQuestion],
        operation: str,
        max_tries: int | None = None,
        timeout: int | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> DirectRequestBuilder[DecisionResponse]:
        """Fluent builder for a System One decision (TypeSafe Jev); ``.call(model)`` sends it.

        ``state`` is the program state to decide over; ``questions`` maps a key to a typed
        ``DecisionQuestion`` (choice/score/noul). ``operation`` tags the usage row.
        """
        request = DecisionRequest(
            model="",
            state=state,
            questions=questions,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/decisions", "Decision", DecisionResponse)

    def moderate(
        self,
        input: str | list[str],  # noqa: A002
        *,
        operation: str,
        prompt: str | None = None,
        max_tries: int | None = None,
        timeout: int | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> DirectRequestBuilder[ModerationResponse]:
        """Fluent builder for a safety verdict on one or more texts; ``prompt`` judges them as replies to it."""
        request = ModerationRequest(
            model="",
            input=input,
            prompt=prompt,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/moderations", "Moderation", ModerationResponse)

    def ocr(
        self,
        document: OCRDocument,
        *,
        operation: str,
        pages: list[int] | None = None,
        include_images: bool = False,
        max_tries: int | None = None,
        timeout: int | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> DirectRequestBuilder[OCRResponse]:
        """Fluent builder for an OCR call; ``.call(model)`` sends it and returns per-page markdown."""
        request = OCRRequest(
            model="",
            document=document,
            pages=pages,
            include_images=include_images,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/ocr", "OCR", OCRResponse)

    def realtime(
        self,
        model: str,
        *,
        purpose: str = "converse",
        session_id: str | None = None,
        **config: Any,
    ) -> RealtimeConnection:
        """Open a live-voice session: ``async with client.realtime(model) as rt: ... async for ev in rt``.

        ``purpose`` is ``converse`` (speech-to-speech), ``transcribe`` (STT) or ``speak`` (TTS). ``config``
        takes any ``RealtimeSessionConfig`` field (voice, language, system_instruction, tools, output_sample_rate,
        reasoning_effort, temperature, video_fps, …). Returns an async context manager, not awaitable on its own.
        """
        from .realtime_client import PURPOSE_ENDPOINT, RealtimeConnection

        endpoint = PURPOSE_ENDPOINT.get(purpose, purpose)
        session_config = RealtimeSessionConfig(model=model, **config)
        scheme = "wss" if self._base_url.startswith("https") else "ws"
        host = self._base_url.split("://", 1)[-1]
        query = urlencode({k: v for k, v in {"model": model, "session_id": session_id}.items() if v})
        ws_url = f"{scheme}://{host}/v1/realtime/{endpoint}?{query}"
        return RealtimeConnection(
            ws_url,
            self._api_key,
            session_config,
            output_sample_rate=session_config.output_sample_rate,
            usage_callbacks=list(self._usage_callbacks),
        )

    def realtime_endpoint(self, *, operation: str, session_id: str | None = None) -> RealtimeEndpoint:
        """Gate's realtime base URL, key and billing headers, for a vendor's own client pointed at Gate; one socket or many."""
        headers = {"X-Gate-Operation": self._resolve_operation(operation)}
        if self._default_plan:
            headers["X-Gate-Plan"] = self._default_plan
        if self._byok_plan is not None:
            headers[BYOK_PLAN_HEADER] = self._byok_plan.to_header()
        if session_id:
            headers["X-Gate-Session-Id"] = session_id
        return RealtimeEndpoint(base_url=f"{self._base_url}/v1/realtime", api_key=self._api_key, headers=headers)

    def transcribe(
        self,
        audio_b64: str,
        *,
        operation: str,
        language: str | None = None,
        response_format: str = "text",
        prompt: str | None = None,
        temperature: float | None = None,
        diarize: bool = False,
        max_tries: int | None = None,
        timeout: int | None = None,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> DirectRequestBuilder[AudioResponse]:
        """Fluent builder for audio transcription; ``.call(model)`` sends it.

        ``audio_b64`` is base64 audio; ``operation`` tags the usage row; ``language`` is a BCP-47
        hint; ``response_format`` is one of ``text`` / ``json`` / ``verbose_json`` / ``srt`` / ``vtt``.
        ``prompt`` biases decoding (domain vocabulary, spelling); ``temperature`` sets the sampling temperature.
        ``diarize`` labels each segment with a speaker (Mistral voxtral only).
        """
        request = AudioRequest(
            model="",
            audio=audio_b64,
            operation=self._resolve_operation(operation),
            language=language,
            response_format=response_format,
            prompt=prompt,
            temperature=temperature,
            diarize=diarize,
            max_tries=max_tries,
            timeout=timeout,
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        # Like chat and audio generation: a request that sets its own ``timeout`` / ``max_tries``
        # moves the client ceiling with it. Left at the default, a 600s/1-try transcription
        # still waited the whole three-try ladder (1920s) on a stuck call.
        return self._direct_builder(
            request, "/v1/audio/transcriptions", "Audio transcription", AudioResponse, client_timeout=request_ceiling(request)
        )

    def isolation(
        self,
        audio_b64: str,
        *,
        operation: str,
        duration_seconds: float = 0.0,
        max_tries: int | None = None,
        timeout: int | None = None,
    ) -> DirectRequestBuilder[AudioIsolationResponse]:
        """Fluent builder for audio isolation; ``.call(model)`` sends it.

        ``audio_b64`` is the base64 source; ``operation`` tags the usage row;
        ``duration_seconds`` is used only for usage/billing.
        """
        request = AudioIsolationRequest(
            model="",
            audio=audio_b64,
            operation=self._resolve_operation(operation),
            duration_seconds=duration_seconds,
            max_tries=max_tries,
            timeout=timeout,
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/audio/isolation", "Audio isolation", AudioIsolationResponse)

    def speech_to_speech(
        self,
        audio_b64: str,
        voice: str,
        *,
        operation: str,
        duration_seconds: float = 0.0,
        remove_background_noise: bool = False,
        seed: int | None = None,
        output_format: str = "mp3_44100_128",
        max_tries: int | None = None,
        timeout: int | None = None,
    ) -> DirectRequestBuilder[SpeechToSpeechResponse]:
        """Fluent builder for the voice changer; ``.call(model)`` sends it.

        ``audio_b64`` is the base64 performance and ``voice`` the target voice id —
        the delivery is kept, only the timbre changes. ``operation`` tags the usage
        row; ``duration_seconds`` is used only for usage/billing.
        """
        request = SpeechToSpeechRequest(
            model="",
            audio=audio_b64,
            voice=voice,
            operation=self._resolve_operation(operation),
            duration_seconds=duration_seconds,
            remove_background_noise=remove_background_noise,
            seed=seed,
            output_format=output_format,
            max_tries=max_tries,
            timeout=timeout,
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/audio/speech-to-speech", "Speech to speech", SpeechToSpeechResponse)

    def dub(
        self,
        source_url: str,
        source_lang: str,
        target_lang: str,
        *,
        operation: str,
        duration_seconds: float = 0.0,
        watermark: bool = False,
        max_tries: int | None = None,
        timeout: int | None = None,
    ) -> DirectRequestBuilder[DubbingResponse]:
        """Fluent builder for dubbing; ``.call(model)`` sends it (long-running).

        ``source_url`` is publicly reachable media; ``operation`` tags the usage row;
        ``source_lang`` / ``target_lang`` are ISO-639-1 codes; ``duration_seconds`` is used
        only for usage/billing.
        """
        request = DubbingRequest(
            model="",
            source_url=source_url,
            source_lang=source_lang,
            target_lang=target_lang,
            operation=self._resolve_operation(operation),
            duration_seconds=duration_seconds,
            watermark=watermark,
            max_tries=max_tries,
            timeout=timeout,
            plan=self._default_plan,
        )
        return self._direct_builder(
            request, "/v1/audio/dubbing", "Dubbing", DubbingResponse, client_timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES)
        )

    @overload
    def audio(
        self,
        mode: Literal["speech"],
        *,
        text: str = ...,
        voice: str = ...,
        response_format: TTSFormat = ...,
        speed: float = ...,
        speaker_boost: bool = ...,
        stability: float | None = ...,
        similarity_boost: float | None = ...,
        style: float | None = ...,
        max_tries: int | None = ...,
        timeout: int | None = ...,
        operation: str,
        cache_call: bool | None = ...,
        cache_ttl: int | None = ...,
    ) -> TTSRequestBuilder: ...

    @overload
    def audio(
        self,
        mode: AudioGenMode,
        *,
        prompt: str = ...,
        inputs: list[DialogueTurn] | None = ...,
        music_length_ms: int = ...,
        force_instrumental: bool = ...,
        duration_seconds: float | None = ...,
        prompt_influence: float | None = ...,
        language_code: str | None = ...,
        output_format: str = ...,
        max_tries: int | None = ...,
        timeout: int | None = ...,
        operation: str,
        cache_call: bool | None = ...,
        cache_ttl: int | None = ...,
    ) -> AudioGenRequestBuilder: ...

    def audio(
        self,
        mode: AudioMode,
        *,
        text: str = "",
        voice: str = "alloy",
        response_format: TTSFormat = "mp3",
        speed: float = 1.0,
        speaker_boost: bool = False,
        stability: float | None = None,
        similarity_boost: float | None = None,
        style: float | None = None,
        prompt: str = "",
        inputs: list[DialogueTurn] | None = None,
        music_length_ms: int = 30000,
        force_instrumental: bool = False,
        duration_seconds: float | None = None,
        prompt_influence: float | None = None,
        language_code: str | None = None,
        output_format: str = "mp3_44100_128",
        max_tries: int | None = None,
        timeout: int | None = None,
        operation: str,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> TTSRequestBuilder | AudioGenRequestBuilder:
        """Fluent builder for audio; ``.call(model)`` sends it. ``mode`` picks speech vs generative.

        ``speech`` → TTS (``text`` / ``voice`` / ``response_format`` / ``speed``, plus the ElevenLabs
        voice settings ``speaker_boost`` / ``stability`` / ``similarity_boost`` / ``style``; also supports
        ``.call_stream``). ``music`` / ``sound_effects`` → ``prompt`` (+ length / duration knobs).
        ``dialogue`` → ``inputs`` speaker turns.
        """
        use_cache = self._resolve_cache_call(cache_call)
        ttl = self._resolve_cache_ttl(cache_ttl)
        if mode == "speech":
            request: TTSRequest | AudioGenRequest = TTSRequest(
                model="",
                text=text,
                voice=voice,
                response_format=response_format,
                speed=speed,
                speaker_boost=speaker_boost,
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                max_tries=max_tries,
                timeout=timeout,
                operation=self._resolve_operation(operation),
                cache_call=use_cache,
                cache_ttl=ttl,
                plan=self._default_plan,
            )
            return TTSRequestBuilder(client=self, request=request, usage_callbacks=list(self._usage_callbacks), budget_check=self._budget)
        request = AudioGenRequest(
            model="",
            mode=mode,
            prompt=prompt,
            inputs=inputs or [],
            music_length_ms=music_length_ms,
            force_instrumental=force_instrumental,
            duration_seconds=duration_seconds,
            prompt_influence=prompt_influence,
            language_code=language_code,
            output_format=output_format,
            max_tries=max_tries,
            timeout=timeout,
            operation=self._resolve_operation(operation),
            cache_call=use_cache,
            cache_ttl=ttl,
            plan=self._default_plan,
        )
        return AudioGenRequestBuilder(client=self, request=request, usage_callbacks=list(self._usage_callbacks), budget_check=self._budget)

    def video(
        self,
        prompt: str = "",
        *,
        aspect_ratio: VideoAspectRatio = "16:9",
        duration_seconds: VideoDuration = 6,
        resolution: VideoResolution = "720p",
        with_audio: bool = False,
        reference_images: list[str] | None = None,
        start_image: str | None = None,
        end_image: str | None = None,
        source_video: VideoSource | None = None,
        input_video: MediaInput | None = None,
        input_audio: MediaInput | None = None,
        speaker_audio: list[MediaInput] | None = None,
        mask_video: MediaInput | None = None,
        segment_points: list[SegmentPoint] | None = None,
        segment_prompt: str | None = None,
        max_tries: int | None = None,
        timeout: int | None = None,
        operation: str,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> VideoRequestBuilder:
        """Fluent builder for text/image-to-video, extension and media models; ``.call(model)`` sends it.

        Args:
            prompt: Text prompt (ignored when ``start_image`` drives image-to-video); may be empty for media
                models that need none (lip sync, removal, segmentation).
            aspect_ratio: ``16:9``, ``9:16``, ``1:1``, ``4:3``, ``3:4``, ``3:2``, ``2:3``, ``21:9`` or ``9:21``; the model's
                ``VideoLimits.aspect_ratios`` lists what it renders.
            duration_seconds: Clip length, 1 to 30 seconds; the model's ``VideoLimits.durations``
                lists what it accepts, and ``min_duration_by_resolution`` may lengthen it.
            resolution: ``480p``, ``720p``, ``768p``, ``1080p`` or ``4k``, within the model's
                ``VideoLimits.resolutions``.
            with_audio: Whether to generate an audio track.
            reference_images: Base64 style/content references (ignored with start/end frames).
            start_image: Base64 first frame (image-to-video).
            end_image: Base64 last frame.
            source_video: Clip to extend by ~7s at 720p, built from a previous response's
                ``video_uri`` and ``deployment_id``; ``duration_seconds``, ``resolution`` and
                the image inputs are then ignored.
            input_video: Clip a media model works on (lip sync, motion transfer, edit, removal, segmentation);
                pass anything large by ``url``.
            input_audio: Speech for lip sync or a talking avatar.
            speaker_audio: One speech track per speaker for a multi-speaker avatar (``VideoLimits.speakers``).
            mask_video: Mask clip for removal, white marking what to remove.
            segment_points: Clicks on the object to segment, normalised to 0..1.
            segment_prompt: Text naming what to segment or remove.
            max_tries: Per-call upstream attempts; overrides the model default.
            timeout: Per-call upstream timeout in seconds; overrides the model default.
            operation: Caller-supplied usage tag, echoed onto the usage log row.
            cache_call: Whether to use the gateway response cache; overrides the client
                default. ``None`` defers to the API key's server-side default.
            cache_ttl: Response-cache lifetime in seconds when caching is active; overrides
                the client default. Caching itself is enabled by ``cache_call``.
        """
        request = VideoRequest(
            model="",
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            with_audio=with_audio,
            reference_images=reference_images,
            start_image=start_image,
            end_image=end_image,
            source_video=source_video,
            input_video=input_video,
            input_audio=input_audio,
            speaker_audio=speaker_audio,
            mask_video=mask_video,
            segment_points=segment_points,
            segment_prompt=segment_prompt,
            max_tries=max_tries,
            timeout=timeout,
            operation=self._resolve_operation(operation),
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return VideoRequestBuilder(client=self, request=request, usage_callbacks=list(self._usage_callbacks), budget_check=self._budget)

    def responses_request(
        self,
        input: JsonValue,  # noqa: A002
        *,
        extra_body: JsonDict | None = None,
        operation: str,
        max_tries: int | None = None,
        timeout: int | None = None,
    ) -> DirectRequestBuilder[ResponsesResponse]:
        """Fluent builder proxying a raw OpenAI Responses call (escape hatch — discouraged).

        Prefer ``.request(...).call(...)`` / ``.with_tools(...)``: this bypasses Gate's typed
        request normalization, for Responses-API features the unified chat surface lacks.
        ``input`` is a string or list of input items; only ``input`` / ``extra_body`` are forwarded.
        """
        warnings.warn(
            "LLMClient.responses_request() is an escape hatch that bypasses Gate's unified request/usage "
            "handling; prefer .request(...).call(...) or .with_tools(...).",
            LLMEscapeHatchWarning,
            stacklevel=2,
        )
        request = ResponsesRequest(
            model="",
            input=input,
            extra_body=extra_body,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/responses", "Responses", ResponsesResponse, client_timeout=request_ceiling(request))

    def vision(
        self,
        images: list[str],
        *,
        operation: str,
        max_tries: int | None = None,
        timeout: int | None = None,
    ) -> DirectRequestBuilder[VisionLLMResponse]:
        """Fluent builder for vision OCR; ``.call(model)`` sends it. ``images`` are base64-encoded; ``operation`` tags the usage row."""
        request = VisionOCRRequest(
            model="",
            images=images,
            operation=self._resolve_operation(operation),
            max_tries=max_tries,
            timeout=timeout,
            plan=self._default_plan,
        )
        return self._direct_builder(request, "/v1/vision/ocr", "Vision OCR", VisionLLMResponse)

    def image(
        self,
        prompt: str = "",
        *,
        images: list[bytes] | None = None,
        b64_images: list[str] | None = None,
        mask: str | None = None,
        n: int = 1,
        quality: ImageQuality = "medium",
        size: ImageSize | None = (1024, 1024),
        aspect_ratio: AspectRatio | None = None,
        background: Literal["transparent", "opaque", "auto"] | None = None,
        output_format: Literal["png", "jpeg", "webp"] | None = None,
        output_compression: int | None = None,
        partial_images: int = 3,
        max_tries: int | None = None,
        timeout: int | None = None,
        operation: str,
        cache_call: bool | None = None,
        cache_ttl: int | None = None,
    ) -> ImageRequestBuilder:
        """Fluent builder for image generation / edit; ``.call(model)`` sends it.

        Pass input images as raw bytes (``images``) and/or already-encoded base64
        (``b64_images``); supplying either switches the call to edit mode. ``prompt`` may be
        empty for a task model (``ImageLimits.task``, e.g. ``remove_background``), whose PNG
        comes back with its alpha channel in ``data[0].b64``. ``cache_call`` /
        ``cache_ttl`` / ``max_tries`` / ``timeout`` default to the client's; ``operation`` tags the usage row;
        the rest mirror ``ImageRequest``.
        """
        encoded = [base64.b64encode(b).decode() for b in images or []] + list(b64_images or [])
        request = ImageRequest(
            model="",
            prompt=prompt,
            images=encoded or None,
            mask=mask,
            n=n,
            quality=quality,
            size=size,
            aspect_ratio=aspect_ratio,
            background=background,
            output_format=output_format,
            output_compression=output_compression,
            partial_images=partial_images,
            max_tries=max_tries,
            timeout=timeout,
            operation=self._resolve_operation(operation),
            cache_call=self._resolve_cache_call(cache_call),
            cache_ttl=self._resolve_cache_ttl(cache_ttl),
            plan=self._default_plan,
        )
        return ImageRequestBuilder(client=self, request=request, usage_callbacks=list(self._usage_callbacks), budget_check=self._budget)

    async def list_models(self, locale: str | None = None) -> list[ModelInfo]:
        """GET /v1/models — registered models; ``locale`` ("all" or a code) keeps translations, omitted drops them."""
        response = await self._http.get("/v1/models", params={"locale": locale} if locale else None)
        _raise_for_status(response)
        return [ModelInfo.model_validate(item) for item in response.json()]

    async def _catalog_by_name(self, *, refresh: bool = False) -> dict[str, ModelInfo]:
        """The ``/v1/models`` snapshot keyed by name, cached for ``CATALOG_CACHE_TTL`` and shared across views."""
        box = self._catalog_box
        fresh = box["by_name"] is not None and (time.monotonic() - box["at"]) < CATALOG_CACHE_TTL
        if refresh or not fresh:
            box["by_name"] = {m.name: m for m in await self.list_models()}
            box["at"] = time.monotonic()
        return box["by_name"]

    async def _list_price(self, model: str, plan: str | None) -> ListPrice | None:
        """``model``'s list price on ``plan``, cached and shared across views; ``None`` when Gate can't say within ``PRICE_WAIT``."""
        return await self._prices.get(model, plan, self._fetch_list_price)

    async def _fetch_list_price(self, model: str, plan: str | None) -> ListPrice:
        """GET /v1/models/{model}: the prices Gate lists ``model`` at, an image's too. A group is priced as what it serves on ``plan``."""
        response = await self._http.get(
            f"/v1/models/{quote(model, safe='')}", params={"plan": plan} if plan else None, timeout=PRICE_FETCH_TIMEOUT
        )
        _raise_for_status(response)
        info = ModelInfo.model_validate(response.json())
        return ListPrice(input=info.input_token_price, output=info.output_token_price, image=ImagePrice.of(info))

    async def preload_catalog(self) -> None:
        """Warm the cached ``/v1/models`` snapshot that ``model_attributes()`` reads, so later lookups do no I/O."""
        await self._catalog_by_name(refresh=True)

    async def model_attributes(
        self,
        attributes: Sequence[str],
        models: Sequence[str] | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Read named attributes for the given models from a cached ``/v1/models`` snapshot.

        Each name resolves as a ``ModelInfo`` field first (e.g. ``context_window``, ``input_token_price``),
        else from ``extra_attributes`` (e.g. ``model_intelligence_level``); an unknown model or attribute
        yields ``None``. The catalog is fetched once and reused (``refresh=True`` re-fetches,
        ``preload_catalog()`` warms it), so repeated lookups do no network I/O.

        Args:
            attributes: attribute names to read.
            models: model names, aliases or groups; ``None`` reads every known model.
            refresh: re-fetch the catalog before reading.

        Returns: ``{model_name: {attribute: value}}``.
        """
        catalog = await self._catalog_by_name(refresh=refresh)
        names = list(models) if models is not None else list(catalog)
        return {name: {attr: _model_attribute(catalog.get(name), attr) for attr in attributes} for name in names}

    async def models_missing_locales(self) -> list[JsonDict]:
        """GET /v1/model-locales/missing — models lacking a description in one or more tracked locales. Needs a dev key."""
        response = await self._http.get("/v1/model-locales/missing")
        _raise_for_status(response)
        return response.json()

    async def set_model_locales(self, model_id: str, descriptions: dict[str, str | None], *, replace: bool = False) -> JsonDict:
        """PUT /v1/model-locales/{model_id} — merge (or ``replace``) a model's per-locale descriptions. Needs a dev key."""
        response = await self._http.put(f"/v1/model-locales/{model_id}", json={"descriptions": descriptions, "replace": replace})
        _raise_for_status(response)
        return response.json()

    async def create_model(self, model: JsonDict) -> JsonDict:
        """POST /admin/models — create a complete model; the server rejects incomplete ones. Needs the admin secret or an admin key."""
        response = await self._http.post("/admin/models", json=model)
        _raise_for_status(response)
        return response.json()

    async def update_model(self, model_id: str, changes: JsonDict) -> JsonDict:
        """PATCH /admin/models/{id} — adjust prices, tier, status, reasoning ladder or traits (``extra_attributes`` merges). Needs admin."""
        response = await self._http.patch(f"/admin/models/{model_id}", json=changes)
        _raise_for_status(response)
        return response.json()

    async def create_deployment(self, deployment: JsonDict) -> JsonDict:
        """POST /admin/deployments — add one route to a model; returns the row plus verify/heavy-test next steps. Needs admin."""
        response = await self._http.post("/admin/deployments", json=deployment)
        _raise_for_status(response)
        return response.json()

    async def update_deployment(self, deployment_id: str, changes: JsonDict) -> JsonDict:
        """PATCH /admin/deployments/{id} — change priority, ktpm, max_output_tokens, prices or status. Needs admin."""
        response = await self._http.patch(f"/admin/deployments/{deployment_id}", json=changes)
        _raise_for_status(response)
        return response.json()

    async def admin_credentials(self) -> list[JsonDict]:
        """GET /admin/credentials — credential accounts with deployment counts; no secrets or endpoints. Needs admin."""
        response = await self._http.get("/admin/credentials")
        _raise_for_status(response)
        return response.json()

    async def admin_api_providers(self) -> list[JsonDict]:
        """GET /admin/api-providers — the API dialects a deployment can speak. Needs admin."""
        response = await self._http.get("/admin/api-providers")
        _raise_for_status(response)
        return response.json()

    async def admin_hosting_providers(self) -> list[JsonDict]:
        """GET /admin/hosting-providers — the infra providers a deployment can run on. Needs admin."""
        response = await self._http.get("/admin/hosting-providers")
        _raise_for_status(response)
        return response.json()

    async def list_extra_attributes(self) -> list[ExtraAttributeName]:
        """GET /v1/extra-attributes — the registered extra-attribute names."""
        response = await self._http.get("/v1/extra-attributes")
        _raise_for_status(response)
        return [ExtraAttributeName.model_validate(item) for item in response.json()]

    async def list_plans(self) -> list[PlanInfo]:
        """GET /v1/plans — the hosting plans (cost/infra tiers)."""
        response = await self._http.get("/v1/plans")
        _raise_for_status(response)
        return [PlanInfo.model_validate(item) for item in response.json()]

    async def plan_models(self, plan: str, *, purpose: str | None = None) -> list[ModelInfo]:
        """GET /v1/plans/{plan}/models — models reachable on ``plan`` as full ModelInfo, optionally filtered by purpose."""
        params = {"purpose": purpose} if purpose is not None else None
        response = await self._http.get(f"/v1/plans/{plan}/models", params=params)
        _raise_for_status(response)
        return [ModelInfo.model_validate(item) for item in response.json()]

    async def available_models(self, *, purpose: str | None = None) -> list[ModelInfo]:
        """Models reachable on this client's configured plan (``default_plan``), as full ModelInfo."""
        if self._default_plan is None:
            raise ValueError("available_models() needs the client to be built with a default_plan")
        return await self.plan_models(self._default_plan, purpose=purpose)

    async def verify_profile(
        self,
        model: str,
        *,
        only: list[str] | None = None,
        deployment: str | None = None,
        every_replica: bool = False,
        include_parked: bool = False,
    ) -> JsonDict:
        """POST /v1/verify/runs (wait=true) — what each endpoint really accepts, against what the catalog claims.

        The run is recorded on the gateway; a passing one is what lets the deployment (or model) be activated.
        Requires a ``dev`` API key (403 otherwise). Every probe is one live call, so this spends money.
        """
        payload = {
            "model": model,
            "only": only or [],
            "deployment_id": deployment,
            "every_replica": every_replica,
            "include_parked": include_parked,
            "wait": True,
        }
        try:
            response = await self._http.post("/v1/verify/runs", json=payload, timeout=VERIFY_CLIENT_TIMEOUT)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Verification of {model!r} timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc
        _raise_for_status(response)
        return response.json()

    async def verify_probes(self, *, purpose: str = "chat", model: str | None = None) -> list[JsonDict]:
        """GET /v1/verify/probes — the suite a verification runs, for a purpose or one model. Requires a ``dev`` API key."""
        response = await self._http.get("/v1/verify/probes", params={"purpose": purpose, **({"model": model} if model else {})})
        _raise_for_status(response)
        return response.json()

    async def list_api_key_names(self) -> list[ApiKeyName]:
        """GET /v1/usage/keys — every API key name. Requires a ``dev`` API key (403 otherwise).

        The usage routes are addressed by key *name*, so this is how you learn the valid ones.
        """
        response = await self._http.get("/v1/usage/keys")
        _raise_for_status(response)
        return [ApiKeyName.model_validate(item) for item in response.json()]

    async def list_mcp_servers(self) -> list[dict[str, Any]]:
        """GET /v1/mcp/servers — every configured MCP server (slug, name, type, enabled). Requires a ``dev`` key."""
        response = await self._http.get("/v1/mcp/servers")
        _raise_for_status(response)
        return list(response.json())

    async def mcp_usage(self, *, since: str | None = None) -> list[dict[str, Any]]:
        """GET /v1/mcp/usage — per-server MCP tool-call volume, error rate and latency. Requires a ``dev`` key."""
        params = {"since": since} if since else None
        response = await self._http.get("/v1/mcp/usage", params=params)
        _raise_for_status(response)
        return list(response.json())

    async def mcp_usage_errors(
        self,
        *,
        since: str = "24h",
        until: str | None = None,
        servers: list[str] | None = None,
        tools: list[str] | None = None,
        kinds: list[str] | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """GET /v1/mcp/usage/errors — MCP tool-call failures grouped by server, tool and kind.

        ``servers`` filters by server *slug*; an unknown slug is a 404 rather than an empty
        result, so a typo can't read as "nothing failed there". Requires a ``dev`` key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("limit", limit)]
        if until:
            params.append(("until", until))
        params += [("server", s) for s in servers or []]
        params += [("tool", t) for t in tools or []]
        params += [("kind", k) for k in kinds or []]
        response = await self._http.get("/v1/mcp/usage/errors", params=params)
        _raise_for_status(response)
        return dict(response.json())

    async def mcp_usage_samples(
        self,
        *,
        since: str = "24h",
        until: str | None = None,
        servers: list[str] | None = None,
        tools: list[str] | None = None,
        statuses: list[str] | None = None,
        kinds: list[str] | None = None,
        search: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """GET /v1/mcp/usage/samples — individual MCP tool calls, newest first.

        ``search`` matches a substring of the recorded detail. Requires a ``dev`` key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("limit", limit)]
        if until:
            params.append(("until", until))
        if search:
            params.append(("search", search))
        params += [("server", s) for s in servers or []]
        params += [("tool", t) for t in tools or []]
        params += [("status", s) for s in statuses or []]
        params += [("kind", k) for k in kinds or []]
        response = await self._http.get("/v1/mcp/usage/samples", params=params)
        _raise_for_status(response)
        return list(response.json())

    async def mcp_usage_breakdown(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
        group: str = "server",
        servers: list[str] | None = None,
        tools: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """GET /v1/mcp/usage/breakdown — call volume, errors and latency per server or per tool.

        ``group="server+tool"`` splits each server by the tool called. Requires a ``dev`` key.
        """
        params: list[tuple[str, str | int | float | None]] = [("group", group)]
        if since:
            params.append(("since", since))
        if until:
            params.append(("until", until))
        params += [("server", s) for s in servers or []]
        params += [("tool", t) for t in tools or []]
        response = await self._http.get("/v1/mcp/usage/breakdown", params=params)
        _raise_for_status(response)
        return list(response.json())

    async def mcp_usage_timeseries(
        self,
        *,
        since: str = "24h",
        until: str | None = None,
        interval: str = "1h",
        servers: list[str] | None = None,
        tools: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """GET /v1/mcp/usage/timeseries — MCP calls, failures and latency per time bucket.

        ``interval`` is a bucket width (``5m``, ``1h``, ``1d``). Requires a ``dev`` key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("interval", interval)]
        if until:
            params.append(("until", until))
        params += [("server", s) for s in servers or []]
        params += [("tool", t) for t in tools or []]
        response = await self._http.get("/v1/mcp/usage/timeseries", params=params)
        _raise_for_status(response)
        return list(response.json())

    async def list_mcp_server_rows(self, *, slug: str | None = None) -> list[dict[str, Any]]:
        """GET /admin/mcp/servers — the MCP catalogue rows as stored (one with ``slug``), config included. Requires an ``mcp_edit`` key."""
        response = await self._http.get("/admin/mcp/servers", params={"slug": slug} if slug else None)
        _raise_for_status(response)
        return list(response.json())

    async def list_mcp_categories(self) -> list[dict[str, Any]]:
        """GET /admin/mcp/categories — the shelves a catalogue row sits on. Requires an ``mcp_edit`` key."""
        response = await self._http.get("/admin/mcp/categories")
        _raise_for_status(response)
        return list(response.json())

    async def validate_mcp_server_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """POST /admin/mcp/servers/validate — whether a json row's spec builds, and the tools it yields. Requires an ``mcp_edit`` key."""
        response = await self._http.post("/admin/mcp/servers/validate", json=config)
        _raise_for_status(response)
        return dict(response.json())

    async def create_mcp_server(self, row: dict[str, Any]) -> dict[str, Any]:
        """POST /admin/mcp/servers — add a catalogue row. Requires an ``mcp_edit`` key."""
        response = await self._http.post("/admin/mcp/servers", json=row)
        _raise_for_status(response)
        return dict(response.json())

    async def update_mcp_server(self, server_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        """PATCH /admin/mcp/servers/{id} — top-level fields replaced, ``config`` merged key by key. Requires an ``mcp_edit`` key."""
        response = await self._http.patch(f"/admin/mcp/servers/{server_id}", json=changes)
        _raise_for_status(response)
        return dict(response.json())

    async def fetch_mcp_server_icon(self, server_id: str) -> dict[str, Any]:
        """POST /admin/mcp/servers/{id}/fetch-icon — the gate inlines the row's https icon. Requires an ``mcp_edit`` key."""
        response = await self._http.post(f"/admin/mcp/servers/{server_id}/fetch-icon")
        _raise_for_status(response)
        return dict(response.json())

    async def mcp_server_tools(self, server_id: str) -> list[dict[str, Any]]:
        """GET /admin/mcp/servers/{id}/tools — what the gate lists for the row, built the way it mounts it. Requires an ``mcp_edit`` key."""
        response = await self._http.get(f"/admin/mcp/servers/{server_id}/tools")
        _raise_for_status(response)
        return list(response.json())

    async def mcp_server_revisions(self, server_id: str) -> list[dict[str, Any]]:
        """GET /admin/mcp/servers/{id}/revisions — who changed which fields of the row, newest first. Requires an ``mcp_edit`` key."""
        response = await self._http.get(f"/admin/mcp/servers/{server_id}/revisions")
        _raise_for_status(response)
        return list(response.json())

    async def usage_errors(
        self,
        *,
        since: str = "24h",
        keys: list[str] | None = None,
        models: list[str] | None = None,
        operations: list[str] | None = None,
        statuses: list[str] | None = None,
        limit: int = 50,
    ) -> ErrorReport:
        """GET /v1/usage/errors — what failed in a window, grouped, worst first.

        ``since`` is a duration (``24h``, ``7d``, ``90m``, ``2w``) or an ISO timestamp.
        ``keys`` filters by API key *name*; an unknown name is a 404 rather than an empty
        result, so a typo can't read as "nothing failed". Requires a ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("limit", limit)]
        params += [("key", k) for k in keys or []]
        params += [("model", m) for m in models or []]
        params += [("operation", o) for o in operations or []]
        params += [("status", s) for s in statuses or []]
        response = await self._http.get("/v1/usage/errors", params=params)
        _raise_for_status(response)
        return ErrorReport.model_validate(response.json())

    async def usage_error_samples(
        self,
        *,
        since: str = "24h",
        keys: list[str] | None = None,
        statuses: list[str] | None = None,
        operations: list[str] | None = None,
        search: str | None = None,
        replayable_only: bool = False,
        limit: int = 20,
    ) -> list[ErrorSample]:
        """GET /v1/usage/error-samples — individual failed calls, newest first.

        ``search`` matches a substring of the provider's error message. Requires a ``dev`` key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("limit", limit)]
        params += [("key", k) for k in keys or []]
        params += [("status", s) for s in statuses or []]
        params += [("operation", o) for o in operations or []]
        if search:
            params.append(("search", search))
        if replayable_only:
            params.append(("replayable_only", "true"))
        response = await self._http.get("/v1/usage/error-samples", params=params)
        _raise_for_status(response)
        return [ErrorSample.model_validate(item) for item in response.json()]

    async def usage_payload(self, log_id: str) -> StoredPayload:
        """GET /v1/usage/payload/{log_id} — the request body behind a failed call.

        404 when nothing was stored: bodies are kept only for failures that reached a
        provider, so successes and routing refusals have nothing to replay. Requires a
        ``dev`` API key.
        """
        response = await self._http.get(f"/v1/usage/payload/{log_id}")
        _raise_for_status(response)
        return StoredPayload.model_validate(response.json())

    async def usage_latency(
        self,
        *,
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
        sample: int | None = None,
    ) -> list[LatencyRow]:
        """GET /v1/usage/latency — TTFT/duration percentiles and decode speed per model or deployment.

        ``buckets`` are input-token edges (``[2000, 20000]``) that split each group by prompt
        size — the way to tell queueing from prompt processing. Percentiles cannot be
        pre-aggregated, so windows past two days are row-sampled; every row reports the
        ``sample_pct`` used and ``sample`` overrides it. ``keys`` filters by API key *name*;
        ``ttft_calls / stream_calls`` is the TTFT coverage. Requires a ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("group", group), ("limit", limit)]
        params += [("model", m) for m in models or []]
        params += [("deployment", d) for d in deployments or []]
        params += [("hosting_provider", h) for h in hosting_providers or []]
        params += [("key", k) for k in keys or []]
        params += [("status", s) for s in statuses or []]
        if buckets:
            params.append(("buckets", ",".join(str(b) for b in buckets)))
        if min_calls > 1:
            params.append(("min_calls", min_calls))
        if sample is not None:
            params.append(("sample", sample))
        response = await self._http.get("/v1/usage/latency", params=params)
        _raise_for_status(response)
        return [LatencyRow.model_validate(item) for item in response.json()]

    async def usage_redirects(self, *, since: str = "24h", limit: int = 20) -> RedirectReport:
        """GET /v1/usage/redirects — calls served on a model other than the one requested, by alias or fallback hop.

        The way to catch a fallback that costs more than its primary. Requires a ``dev`` API key.
        """
        response = await self._http.get("/v1/usage/redirects", params=[("since", since), ("limit", limit)])
        _raise_for_status(response)
        return RedirectReport.model_validate(response.json())

    async def fallback_health(self, *, purpose: str = "chat") -> list[FallbackHealthRow]:
        """GET /v1/fallback-health — models whose fallback chain cannot catch them. Requires a ``dev`` API key."""
        response = await self._http.get("/v1/fallback-health", params=[("purpose", purpose)])
        _raise_for_status(response)
        return [FallbackHealthRow.model_validate(item) for item in response.json()]

    async def usage_timeseries(
        self,
        *,
        since: str = "24h",
        interval: str = "1h",
        models: list[str] | None = None,
        deployments: list[str] | None = None,
        hosting_providers: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> list[TimeseriesPoint]:
        """GET /v1/usage/timeseries — calls, failures, median TTFT and duration, and cost per time bucket.

        ``interval`` is the bucket width (``5m``, ``1h``, ``1d``); the window is capped at 500
        buckets. Requires a ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("interval", interval)]
        params += [("model", m) for m in models or []]
        params += [("deployment", d) for d in deployments or []]
        params += [("hosting_provider", h) for h in hosting_providers or []]
        params += [("key", k) for k in keys or []]
        response = await self._http.get("/v1/usage/timeseries", params=params)
        _raise_for_status(response)
        return [TimeseriesPoint.model_validate(item) for item in response.json()]

    async def usage_stats(
        self,
        *,
        since: str = "24h",
        group: str = "model",
        models: list[str] | None = None,
        keys: list[str] | None = None,
        operations: list[str] | None = None,
        limit: int = 50,
    ) -> list[StatsRow]:
        """GET /v1/usage/stats — volume, error rate and spend per model, key or operation.

        The denominators ``usage_errors`` lacks: total calls next to failures. Requires a
        ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("group", group), ("limit", limit)]
        params += [("model", m) for m in models or []]
        params += [("key", k) for k in keys or []]
        params += [("operation", o) for o in operations or []]
        response = await self._http.get("/v1/usage/stats", params=params)
        _raise_for_status(response)
        return [StatsRow.model_validate(item) for item in response.json()]

    async def list_deployments(
        self,
        *,
        models: list[str] | None = None,
        hosting_providers: list[str] | None = None,
        statuses: list[str] | None = None,
    ) -> list[DeploymentInfo]:
        """GET /v1/usage/deployments — deployment configuration + health by name; no ids, no secrets.

        Requires a ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = []
        params += [("model", m) for m in models or []]
        params += [("hosting_provider", h) for h in hosting_providers or []]
        params += [("status", s) for s in statuses or []]
        response = await self._http.get("/v1/usage/deployments", params=params)
        _raise_for_status(response)
        return [DeploymentInfo.model_validate(item) for item in response.json()]

    async def usage_samples(
        self,
        *,
        since: str = "24h",
        keys: list[str] | None = None,
        models: list[str] | None = None,
        deployments: list[str] | None = None,
        statuses: list[str] | None = None,
        operations: list[str] | None = None,
        search: str | None = None,
        min_ttft_ms: int | None = None,
        min_duration_ms: int | None = None,
        include_route: bool = False,
        include_preview: bool = False,
        replayable_only: bool = False,
        limit: int = 20,
    ) -> list[UsageSample]:
        """GET /v1/usage/samples — individual calls with timings, newest first; successes included on demand.

        ``usage_error_samples`` generalized: pass ``statuses=["SUCCESS"]`` with ``min_ttft_ms``
        to inspect slow successful calls, ``include_route=True`` for the retry/fallback trace.
        Requires a ``dev`` API key.
        """
        params: list[tuple[str, str | int | float | None]] = [("since", since), ("limit", limit)]
        params += [("key", k) for k in keys or []]
        params += [("model", m) for m in models or []]
        params += [("deployment", d) for d in deployments or []]
        params += [("status", s) for s in statuses or []]
        params += [("operation", o) for o in operations or []]
        if search:
            params.append(("search", search))
        if min_ttft_ms is not None:
            params.append(("min_ttft_ms", min_ttft_ms))
        if min_duration_ms is not None:
            params.append(("min_duration_ms", min_duration_ms))
        if include_route:
            params.append(("include_route", "true"))
        if include_preview:
            params.append(("include_preview", "true"))
        if replayable_only:
            params.append(("replayable_only", "true"))
        response = await self._http.get("/v1/usage/samples", params=params)
        _raise_for_status(response)
        return [UsageSample.model_validate(item) for item in response.json()]

    async def model_plan_matrix(self) -> list[ModelPlanRow]:
        """GET /v1/model-plan-matrix — every model and the plans it is reachable on.

        Use it to build a ``call_prefer([...])`` list covering every plan an app serves
        (see the ``gate-llmax agent`` MCP ``prefer_list`` tool).
        """
        response = await self._http.get("/v1/model-plan-matrix")
        _raise_for_status(response)
        return [ModelPlanRow.model_validate(item) for item in response.json()]

    async def resolve(
        self,
        model: str,
        *,
        zone_selection: ZoneSelection | None = None,
        hosting_providers: list[str] | None = None,
        plan: str | None = None,
        seed_routing: object | None = None,
        session_id: str | None = None,
    ) -> ResolveResponse:
        """POST /v1/resolve — preview what a chat call to ``model`` would route to, without calling it.

        Returns the resolved model (after redirects), the candidate deployments, and — when a pin key
        is given — the exact deployment selected. ``zone_selection``/``seed_routing`` default to the
        client's (seed hashed as for a real call), so this previews what ``.call(model)`` would do here.
        """
        request = ResolveRequest(
            model=model,
            zone_selection=zone_selection if zone_selection is not None else self._default_zone_selection,
            hosting_providers=hosting_providers if hosting_providers is not None else self._default_hosting_providers,
            plan=plan if plan is not None else self._default_plan,
            seed_routing=seed_to_token(seed_routing) if seed_routing is not None else self._seed_routing_token,
            session_id=session_id,
        )
        response = await self._http.post("/v1/resolve", content=request.model_dump_json(), headers={"Content-Type": "application/json"})
        _raise_for_status(response)
        return ResolveResponse.model_validate(response.json())

    async def _post_json(
        self,
        path: str,
        request: BaseModel,
        label: str,
        client_timeout: float | None = None,
    ) -> httpx.Response:
        """POST a Pydantic request as JSON, mapping transport errors uniformly.

        Shared by the non-streaming media endpoints; ``label`` is woven into the
        raised ``LLMTimeoutError`` / ``LLMConnectionError`` messages.
        """
        try:
            response = await self._http.post(
                path,
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=client_timeout if client_timeout is not None else self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{label} request timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc
        _raise_for_status(response)
        return response

    def _buffered_ceiling(self, request: BaseModel) -> float:
        """A request that sets its own ``timeout`` / ``max_tries`` moves Gate's ceiling, so it must move the client's too."""
        if getattr(request, "timeout", None) is None and getattr(request, "max_tries", None) is None:
            return self._timeout
        return max(self._timeout, request_ceiling(request))

    async def _send_audio_gen(self, request: AudioGenRequest) -> AudioGenResponse:
        """POST to /v1/audio/generations and return an ``AudioGenResponse`` (long-running)."""
        response = await self._post_json(
            "/v1/audio/generations", request, "Audio generation", client_timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES)
        )
        return AudioGenResponse.model_validate(response.json())

    async def _send(self, request: LLMRequest, *, priority: int = 0) -> LLMResponse:
        """POST to /v1/chat/completions, throttled by the client's rate limiter (no-op when unset)."""
        request, extensions = await self._before_sending(request)
        ceiling = self._buffered_ceiling(request)
        async with self._limiter.guard(priority):
            try:
                response = await self._http.post(
                    "/v1/chat/completions",
                    content=request.model_dump_json(),
                    headers=_json_headers(request),
                    # Explicit: a shared httpx_aclient must not decide this client's ceiling.
                    timeout=ceiling,
                    extensions=extensions,
                )
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(f"Client-side ceiling ({ceiling:.0f}s) hit before the gateway answered: {exc}") from exc
            except httpx.ConnectError as exc:
                raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc

            _raise_for_status(response)
            result = LLMResponse.model_validate(response.json())
        self._limiter.record_tokens(result.usage.input_tokens + result.usage.output_tokens)
        return result

    async def _send_batch(self, request: LLMRequest) -> list[LLMResponse]:
        """POST to /v1/chat/completions with a parallel target — single wire payload, N responses."""
        request, extensions = await self._before_sending(request)
        # Server-side batch wall-clock is `batch_timeout`; client-side httpx timeout must also accommodate it.
        client_timeout = (request.batch_timeout or 180.0) + 30.0
        try:
            response = await self._http.post(
                "/v1/chat/completions",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=client_timeout,
                extensions=extensions,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Batch request timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc

        _raise_for_status(response)
        return [LLMResponse.model_validate(item) for item in response.json()]

    async def _stream_batch(self, request: LLMRequest) -> AsyncIterator[MulticallStreamFrame]:
        """POST with stream=True + ParallelTarget; yield one frame per model completion (in completion order)."""
        request, extensions = await self._before_sending(request)
        client_timeout = (request.batch_timeout or 180.0) + 30.0
        try:
            async with self._http.stream(
                "POST",
                "/v1/chat/completions",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=client_timeout,
                extensions=extensions,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                _raise_for_status(response)
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data: "):
                        continue
                    payload = stripped[len("data: ") :]
                    if payload == "[DONE]":
                        return
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    try:
                        yield MulticallStreamFrame.model_validate(data)
                    except ValueError:
                        continue
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Multicall stream timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc

    async def _stream_once(self, request: LLMRequest, extensions: dict[str, Any] | None = None) -> AsyncIterator[StreamChunk]:
        """One POST with stream=True — the wire leg the retry loop in ``_stream`` drives."""
        async with self._http.stream(
            "POST",
            "/v1/chat/completions",
            content=request.model_dump_json(),
            headers=_json_headers(request),
            timeout=self._stream_timeout,
            extensions=extensions,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
            _raise_for_status(response)
            chunks = StreamResponse(response).__aiter__()
            started = False
            while True:
                # The first frame waits out Gate's whole retry ladder; every frame after it only waits for the next token.
                budget = self._stream_frame_gap if started else self._stream_first_frame
                try:
                    async with asyncio.timeout(budget):
                        chunk = await chunks.__anext__()
                except StopAsyncIteration:
                    return
                except TimeoutError as exc:
                    where = f"{budget:.0f}s frame gap" if started else f"{budget:.0f}s to the first frame"
                    raise LLMTimeoutError(f"Client-side stream ceiling ({where}) hit before the gateway sent a frame: {exc}") from exc
                started = True
                yield chunk

    def _stream(self, request: LLMRequest, *, priority: int = 0) -> AsyncIterator[StreamChunk]:
        """POST with stream=True, throttled by the client's rate limiter (no-op when unset).

        A severed connection restarts here rather than reaching the caller, resuming from the
        text already delivered. Once the attempts are spent the stream ends on a chunk carrying
        ``finish_reason="interrupted"`` instead of raising. Every resumed leg is the same Gate
        request, so the call id is fixed before the first one and each leg sends it. The stream
        returned is a ``MeteredStream``: its ``meter`` records what each leg was sent, delivered
        and reported, for the usage the builder fires however the stream ends.
        """
        if request.call_id is None:
            request = request.model_copy(update={"call_id": new_call_id()})
        meter = StreamMeter()
        return MeteredStream(self._stream_legs(request, priority, meter), meter)

    async def _stream_legs(self, request: LLMRequest, priority: int, meter: StreamMeter) -> AsyncIterator[StreamChunk]:
        """The resume loop behind ``_stream``: one ``_stream_once`` leg per attempt, each recorded on ``meter``."""
        # Once, before the first leg: every resumed leg is the same Gate request.
        request, extensions = await self._before_sending(request)
        async with self._limiter.guard(priority):
            total = 0
            delivered = ""  # text already handed to the caller; the resume point
            tool_started = False
            attempt = 0
            while True:
                meter.start_leg(delivered)
                try:
                    async for chunk in self._stream_once(resume_request(request, delivered) if delivered else request, extensions):
                        if chunk.output_tokens is not None:
                            total = (chunk.input_tokens or 0) + (chunk.output_tokens or 0)
                        if chunk.tool_calls_delta:
                            tool_started = True
                        delivered += chunk.text
                        meter.observe(chunk)
                        yield chunk
                    break
                except httpx.TimeoutException as exc:
                    if isinstance(exc, UNSENT_TIMEOUTS):
                        meter.unsent()
                    gap = self._stream_timeout.read or 0.0
                    msg = f"Client-side stream ceiling ({gap:.0f}s transport read) hit before the gateway sent a frame: {exc}"
                    raise LLMTimeoutError(msg) from exc
                except httpx.ConnectError as exc:
                    meter.unsent()
                    raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc
                except (LLMError, httpx.HTTPStatusError) as exc:
                    # An error status or frame; a timeout is Gate running the leg, not refusing it.
                    if not isinstance(exc, LLMTimeoutError):
                        meter.refused()
                    raise
                except TRANSIENT_STREAM_ERRORS as exc:
                    # A half-streamed tool call has truncated arguments; re-asking would emit
                    # a second call the caller would merge into the first.
                    if tool_started or attempt >= STREAM_MAX_RETRIES:
                        logger.exception("stream: dropped after %d chars, giving up", len(delivered))
                        interrupted = StreamChunk(is_done=True, finish_reason=STREAM_INTERRUPTED)
                        meter.observe(interrupted)
                        yield interrupted
                        break
                    delay = STREAM_RETRY_BACKOFF * 2**attempt
                    attempt += 1
                    logger.warning("stream: dropped after %d chars (%r); resuming in %.1fs (try %d)", len(delivered), exc, delay, attempt)
                    await asyncio.sleep(delay)
        self._limiter.record_tokens(total)

    async def _send_video(self, request: VideoRequest) -> VideoResponse:
        """POST to /v1/videos and return a ``VideoResponse`` (long-running)."""
        response = await self._post_json(
            "/v1/videos", request, "Video generation", client_timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES)
        )
        return VideoResponse.model_validate(response.json())

    async def _send_images(self, request: ImageRequest) -> ImageResponse:
        """POST to /v1/images and return an ``ImageResponse``."""
        try:
            response = await self._http.post(
                "/v1/images",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES),
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Images request timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc
        _raise_for_status(response)
        return ImageResponse.model_validate(response.json())

    async def _stream_images(self, request: ImageRequest) -> AsyncIterator[ImageData | RawUsage]:
        """POST to /v1/images/stream and yield ``ImageData`` frames, then one terminal ``RawUsage``."""
        try:
            async with self._http.stream(
                "POST",
                "/v1/images/stream",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                _raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: ") :].strip()
                    if payload == "[DONE]" or not payload:
                        continue
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict) and "usage" in data:
                        try:
                            yield RawUsage.model_validate(data["usage"])
                        except ValueError:
                            continue
                        continue
                    try:
                        yield ImageData.model_validate(data)
                    except ValueError:
                        continue
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Images stream timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc

    async def _send_tts(self, request: TTSRequest) -> TTSResponse:
        """POST to /v1/audio/speech and return a ``TTSResponse``."""
        try:
            response = await self._http.post(
                "/v1/audio/speech",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES),
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"TTS request timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc
        _raise_for_status(response)
        return TTSResponse.model_validate(response.json())

    async def _stream_tts(self, request: TTSRequest) -> AsyncIterator[bytes]:
        """POST to /v1/audio/speech/stream and yield raw audio bytes as they arrive."""
        try:
            async with self._http.stream(
                "POST",
                "/v1/audio/speech/stream",
                content=request.model_dump_json(),
                headers=_json_headers(request),
                timeout=request_ceiling(request, tries=MEDIA_MAX_TRIES),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                _raise_for_status(response)
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"TTS stream timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"Could not connect to gateway: {exc}") from exc

    async def close(self) -> None:
        """Close the underlying HTTP client.

        No-op when the client was supplied externally via ``httpx_aclient``.
        """
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self: Self) -> Self:
        """Enter the async context manager."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Exit the async context manager."""
        await self.close()


RequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})
ImageRequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})
TTSRequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})
AudioGenRequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})
VideoRequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})
DirectRequestBuilder.model_rebuild(_types_namespace={"LLMClient": LLMClient})


def resume_request(request: LLMRequest, delivered: str) -> LLMRequest:
    """The same request with ``delivered`` fed back as an assistant turn, so the model continues it.

    Built from the original messages, so repeated resumes append one turn rather than a chain.
    """
    resumed = Message(role=MessageRole.ASSISTANT, content=[TextMessage(text=delivered)])
    return request.model_copy(update={"messages": [*request.messages, resumed]})


def seed_to_token(seed: object | None) -> str | None:
    """Hash a seed to an opaque token for deterministic routing (``None`` passes through)."""
    if seed is None:
        return None
    return hashlib.sha256(json.dumps(seed, sort_keys=True, default=str).encode()).hexdigest()


def _json_headers(request: BaseModel) -> dict[str, str]:
    """Headers for POSTing ``request`` to Gate: JSON, and the call id naming it (a fresh one when it carries none)."""
    call_id = getattr(request, "call_id", None) or new_call_id()
    return {"Content-Type": "application/json", CALL_ID_HEADER: str(call_id)}


def _raise_for_status(response: httpx.Response) -> None:
    """Map HTTP error codes to Gate exceptions."""
    code = response.status_code
    if code == 401:
        raise LLMAuthError("Invalid or missing API key")
    if code == 404:
        raise LLMModelNotFoundError(_extract_detail(response.text))
    if code == 400:
        raise LLMContentFilterError(_extract_detail(response.text), content_filter_of(response.text))
    if code == 413:
        raise LLMContextOverflowError(_extract_detail(response.text))
    if code == 422:
        raise LLMCapabilityError(_extract_detail(response.text))
    if code == 409:
        raise LLMError(_extract_detail(response.text))
    if code >= 500:
        raise LLMServerError(f"Gateway server error {code}: {_extract_detail(response.text)}")
    if code >= 400:
        response.raise_for_status()


def content_filter_of(text: str) -> ContentFilter | None:
    """The structured verdict a gateway error body carries next to ``detail``, if any."""
    try:
        verdict = json.loads(text).get("content_filter")
    except (json.JSONDecodeError, AttributeError):
        return None
    return ContentFilter.model_validate(verdict) if isinstance(verdict, dict) else None


def _extract_detail(text: str) -> str:
    """Extract the ``detail`` field from a JSON error body, or return the raw text."""
    try:
        return json.loads(text).get("detail", text)
    except (json.JSONDecodeError, AttributeError):
        return text
