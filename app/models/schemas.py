from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TicketAction(str, Enum):
    AUTO_RESOLVE = "AUTO_RESOLVE"
    SUGGEST = "SUGGEST"
    ESCALATE = "ESCALATE"


class SimilarTicket(BaseModel):
    ticket_id: str | int
    score: float
    subject: str = ""
    body_snippet: str = ""
    resolution: str = ""
    category_mapped: str = ""


class ProcessRequest(BaseModel):
    ticket: str = Field(..., min_length=1, description="Free-text ticket description")


class ProcessResponse(BaseModel):
    ticket: str
    category: str | None = None
    classification_confidence: float | None = None
    similar_tickets: list[SimilarTicket] = Field(default_factory=list)
    resolution: str | None = None
    confidence: float | None = None
    action: TicketAction | None = None
    status: str = "DONE"
    step_logs: list[str] = Field(default_factory=list)
    suggest_automation: bool = False
    rule_hint_category: str | None = None
    raw_llm_extras: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    ok: bool
    mongo: bool
    ollama: bool
    detail: str = ""
