"""Configuration/admin models shared between backend and client."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class DeploymentStatus(StrEnum):
    """Lifecycle / health status of a provider deployment."""

    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    ERRORING = "ERRORING"
    RATE_LIMITED = "RATE_LIMITED"


class ModelPurpose(StrEnum):
    """What kind of operation a model is designed for."""

    CHAT = "chat"
    EMBED = "embed"
    AUDIO = "audio"
    VISION = "vision"
    IMAGES = "images"
    TTS = "tts"
    AUDIO_ISOLATION = "audio_isolation"
    SPEECH_TO_SPEECH = "speech_to_speech"
    DUBBING = "dubbing"
    VIDEO = "video"
    DECISION = "decision"
    OCR = "ocr"
    MODERATION = "moderation"
    REALTIME_STT = "realtime_stt"
    REALTIME_STS = "realtime_sts"
    REALTIME_TTS = "realtime_tts"


class ModelCapabilities(BaseModel):
    """Capability flags for a registered LLM model."""

    supports_tools: bool = False
    supports_images: bool = False
    supports_reasoning: bool = False


class InputImageLimits(BaseModel):
    """What one input image may weigh before Gate re-encodes it for the upstream."""

    max_bytes: int | None = None
    max_edge: int | None = None


class ImageLimits(BaseModel):
    """Output rules for an image model; ``sizes`` (``"1024x1536"``) and ``aspect_ratios`` list the only values it renders."""

    max_dim: int | None = None
    min_megapixels: float | None = None
    step: int = 1
    free_size: bool = False
    sizes: list[str] | None = None
    aspect_ratios: list[str] | None = None
    max_reference_images: int | None = None
    partial_images: bool = False
    qualities: list[str] | None = Field(
        default=None, description="Quality levels the model takes; None when it takes none or they are unknown."
    )
    task: str | None = Field(
        default=None,
        description=(
            "What the model does with its input image: `generate` (also None) or `remove_background`, which takes one image and "
            "no prompt and returns a PNG with alpha. A str, so new values still parse."
        ),
    )


class VideoLimits(BaseModel):
    """Clip rules for a video model; ``reference_durations`` / ``end_frame_durations`` replace ``durations`` when those inputs drive it."""

    resolutions: list[str] | None = None
    durations: list[int] | None = None
    reference_images: bool = True
    reference_durations: list[int] | None = None
    max_reference_images: int | None = None
    end_frame: bool = True
    end_frame_durations: list[int] | None = None
    extend: bool = False
    extend_resolution: str | None = Field(default=None, description="The one resolution an extension renders at, whatever the source.")
    negative_prompt: bool = Field(default=True, description="Whether the model takes a negative prompt; some variants reject the field.")
    aspect_ratios: list[str] | None = Field(default=None, description="Aspect ratios the model renders; None when unknown.")
    audio: str | None = Field(
        default=None,
        description="Audio track: `none`, `optional` (on `with_audio`) or `always`; None when unknown. A str, so new values still parse.",
    )
    min_duration_by_resolution: dict[str, int] | None = Field(
        default=None, description="Shortest clip each resolution renders, e.g. Veo's 8 s at 1080p and 4k; shorter asks are lengthened."
    )
    task: str | None = Field(
        default=None,
        description=(
            "What the model does: `generate` (also None), `lipsync`, `avatar`, `multi_avatar`, `motion_transfer`, `replace`, "
            "`v2v_edit`, `remove` or `segment`. A str, so new values still parse."
        ),
    )
    inputs: list[str] | None = Field(
        default=None, description="Media inputs the model takes: `video`, `audio`, `image`, `mask`, `points`, `prompt`, `references`."
    )
    max_input_seconds: float | None = Field(default=None, description="Longest input video or audio the model takes.")
    speakers: int | None = Field(default=None, description="How many speakers a multi-speaker avatar model animates.")


class ModelTraits(BaseModel):
    """Per-model quirks and limits Gate branches on, editable in the catalog without a deploy."""

    model_config = ConfigDict(extra="ignore")

    tool_call_dialect: Literal["called", "glm_xml", "apertus"] | None = Field(
        default=None,
        description="How tool calls leak into prose: Gemini's `Called: f({...})`, GLM's `<tool_call>` or Apertus's `<|tools_prefix|>`.",
    )
    reasoning_tags: str | None = None
    live_reasoning: bool = Field(default=False, description="Stream reasoning as it arrives instead of holding it until the answer starts.")
    max_tools: int | None = None
    audio_input: bool = False
    video_input: bool = False
    input_image: InputImageLimits | None = None
    image: ImageLimits | None = None
    video: VideoLimits | None = None
    unsupported_params: list[str] | None = Field(
        default=None, description="Sampling params the model 400s on or ignores (temperature, top_p, stop, seed, ...); Gate strips them."
    )
    refuses_top_p_when_greedy: bool = Field(default=False, description="Rejects top_p != 1 under temperature 0 (Mistral).")
    thinking: Literal["effort", "budget"] | None = Field(
        default=None, description="Claude's thinking knobs: adaptive effort, or a token budget on pre-4.6 Claude; None is the effort wire."
    )
    off_levels: bool = Field(default=False, description="`none`/`minimal` switch thinking off instead of being remapped (Claude, Gemini).")
    effort_with_tools: bool = Field(default=True, description="False when the chat-completions wire 400s on reasoning_effort with tools.")
    tool_history: Literal["mistral", "google"] | None = Field(
        default=None, description="Tool-conversation rules to replay history with: Mistral's 9-char ids, Gemini's thought signatures."
    )
    wire: Literal["claude", "nova", "openai"] | None = Field(default=None, description="The body dialect a Bedrock deployment speaks.")
    no_system_role: bool = Field(default=False, description="The chat template has no system role; the system prompt is dropped.")
    mid_conversation_system: bool = Field(
        default=False, description="Takes `system` turns mid-conversation; otherwise Gate folds them into the system prompt."
    )
    context_management: bool = Field(
        default=False, description="Claude that edits and compacts its context server-side; otherwise Gate does it on the history."
    )
    stt_dialect: Literal["whisper"] | None = Field(default=None, description="Transcription formats the model honours (verbose_json).")
    force_diarize: bool = Field(default=False, description="Labels speakers whether or not the caller asked.")
    default_voice: str | None = Field(default=None, description="The voice a text-to-speech call uses when the caller names none.")
    active_params_b: float | None = Field(default=None, description="Active parameters in billions, for the carbon estimate.")
    wh_per_output_token: float | None = Field(default=None, description="Measured energy per output token, overriding the estimate.")


class ModelInfo(BaseModel):
    """Public metadata for a registered model."""

    id: str
    name: str
    pretty_name: str | None = None
    developer_id: str | None = None
    purpose: ModelPurpose = ModelPurpose.CHAT
    status: str = Field(default="ACTIVE", description="Lifecycle: ACTIVE, or DEPRECATED (still served, slated for removal).")
    capabilities: ModelCapabilities
    input_token_price: float = Field(description="USD per 1M input tokens")
    output_token_price: float = Field(description="USD per 1M output tokens")
    input_cache_price: float = Field(description="USD per 1M cached input tokens", default=0.0)
    pricing_category: str = Field(default="normal", description="Cost tier: normal or cheap.")
    max_output_tokens: int | None = None
    context_window: int | None = None
    tools_frozen: bool = Field(default=False, description="Declared tool array is fixed; discovered tools are proxied, not appended.")
    max_tries: int = 2
    timeout: int = 120
    extra_attributes: dict[str, Any] = Field(default_factory=dict, description="Arbitrary per-model attributes (e.g. selection weights).")
    traits: ModelTraits = Field(default_factory=ModelTraits, description="Typed limits: input images, image output, video clip rules.")
    translations: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description='Per-locale description overrides, e.g. {"fr": {"description": "…"}}; the name stays pretty_name across locales.',
    )
    created_at: datetime | None = None
    updated_at: datetime | None = None


class PlanInfo(BaseModel):
    """A hosting plan: a named preset of hosting providers (a cost/infra tier, e.g. ``omicron``)."""

    id: str
    name: str
    description: str | None = None
    sort_order: int = 0
    region_specifiable: bool = Field(default=False, description="Callable as `plan@region` to route only in that region.")


PLAN_REGION_SEPARATOR = "@"


def plan_in_region(plan: str, region: str | None) -> str:
    """``plan`` pinned to ``region`` (``base@us``): Gate routes only there when the plan is region-specifiable, else ignores it."""
    return f"{plan}{PLAN_REGION_SEPARATOR}{region.strip().lower()}" if region else plan


class ModelPlanRow(BaseModel):
    """One model and the plans it is reachable on (has a deployment on an admitted host).

    ``available_plan_ids`` lists the plans a chat/… call to ``model_name`` can succeed under
    (``plan=`` filters routing to that plan's hosting providers). Empty ⇒ reachable on no plan.
    """

    model_id: str
    model_name: str
    purpose: ModelPurpose = ModelPurpose.CHAT
    developer_id: str | None = None
    available_plan_ids: list[str] = Field(default_factory=list)


class FallbackHealthRow(BaseModel):
    """One model whose fallback chain cannot catch it, and why."""

    model: str
    chain: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list, description="`no_chain`, `dangling:<id>`, `no_rung_on_plan`.")
    uncovered_plans: list[str] = Field(default_factory=list, description="Plans reaching this model where no rung is reachable.")


class ExtraAttributeName(BaseModel):
    """A registered extra-attribute name (controlled vocabulary for model `extra_attributes`)."""

    id: str
    name: str
    description: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DeploymentInfo(BaseModel):
    """Public metadata for a model deployment."""

    id: str
    model_id: str
    name: str
    api_provider: str
    hosting_provider: str = ""
    priority: int
    region: str | None = None
    country: str | None = None
    status: DeploymentStatus = DeploymentStatus.ACTIVE
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @computed_field
    @property
    def provider(self) -> str:
        """Deprecated alias of ``api_provider`` — kept on the wire for pre-v0.3 clients."""
        return self.api_provider


class ResolvedDeployment(BaseModel):
    """One candidate deployment a model would route to (as seen by ``/v1/resolve``)."""

    id: str
    name: str
    api_provider: str
    hosting_provider: str = ""
    region: str | None = None
    country: str | None = None
    priority: int
    status: str = "ACTIVE"
    last_error: str | None = Field(default=None, description="Most recent failing-ping error text; None when healthy.")
    selected: bool = Field(default=False, description="True if the call would hit this deployment (only set when a pin key is given).")

    @computed_field
    @property
    def provider(self) -> str:
        """Deprecated alias of ``api_provider`` — kept on the wire for pre-v0.3 clients."""
        return self.api_provider


class FallbackRung(BaseModel):
    """One configured fallback for a model, and its route count under the same filters as the primary."""

    model: str
    deployment_count: int = 0


class ResolveResponse(BaseModel):
    """What a chat call to a given model would resolve to, without making the call."""

    requested_model: str
    resolved_model: str = Field(description="The concrete model after redirect/alias resolution.")
    redirect_from: str | None = Field(default=None, description="Alias name if a model_redirect was hit; None if a real model matched.")
    purpose: ModelPurpose = ModelPurpose.CHAT
    deployment_count: int
    selection_strategy: Literal["pinned", "round_robin"] = Field(
        description="'pinned' when a seed_routing/session_id deterministically selects one deployment; 'round_robin' otherwise.",
    )
    candidates: list[ResolvedDeployment] = Field(description="All active deployments after zone filtering, ordered by priority.")
    all_deployments: list[ResolvedDeployment] = Field(
        default_factory=list,
        description="Every deployment regardless of status (ERROR/INACTIVE/etc) — shows why a model has no routable candidates.",
    )
    selected: ResolvedDeployment | None = Field(
        default=None,
        description="The deployment the call would hit, when deterministic (pin key given). None under round-robin (picked per-call).",
    )
    extra_attributes: dict[str, Any] = Field(default_factory=dict, description="The resolved model's arbitrary attributes.")
    fallbacks: list[FallbackRung] = Field(
        default_factory=list,
        description="Configured fallback chain in order, each with the routes it has here — a 0 means that rung cannot catch this caller.",
    )
