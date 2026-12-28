"""Moderation request and response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .request import CallControl
from .response import LLMCallRecord


class ModerationRequest(CallControl):
    """Request to classify one or more texts for safety."""

    model: str
    input: str | list[str]
    prompt: str | None = Field(default=None, description="The user turn ``input`` answers; set it to judge ``input`` as a model reply.")

    @property
    def texts(self) -> list[str]:
        """``input`` as a list."""
        return [self.input] if isinstance(self.input, str) else self.input


class ModerationResult(BaseModel):
    """The verdict on one text; category names are the model's own."""

    flagged: bool
    categories: list[str] = Field(default_factory=list, description="The categories the text falls in.")
    scores: dict[str, float] = Field(default_factory=dict, description="Score per category, when the model reports them.")
    severity: Literal["safe", "controversial", "unsafe"] | None = Field(default=None, description="Graded verdict; only ``unsafe`` flags.")
    refusal: bool | None = Field(default=None, description="Whether a judged reply refused its prompt, when the model says.")


class ModerationResponse(LLMCallRecord):
    """Response from ``/v1/moderations``: one result per input, in order."""

    results: list[ModerationResult] = Field(default_factory=list)
