import logging

from app.models.schemas import SimilarTicket
from app.services.ollama_json import ollama_chat_json

logger = logging.getLogger(__name__)


SYSTEM = """You are an IT support resolution assistant.
Given a ticket and optional similar past tickets with resolutions, propose a concrete next step / resolution.
Respond with JSON only, no markdown.
Schema: {"resolution": "<string>", "confidence": <number 0-1>}
"""


async def reason_ticket(
    ticket_text: str,
    category: str,
    similar: list[SimilarTicket],
) -> tuple[str, float]:
    lines = []
    for i, s in enumerate(similar, 1):
        lines.append(
            f"{i}. (similarity={s.score:.3f}; dept={s.category_mapped}) subject={s.subject!r}\n"
            f"   past_resolution={s.resolution!r}"
        )
    block = "\n".join(lines) if lines else "(no similar tickets retrieved)"
    user = f"""Category (from classifier): {category}

Ticket:
{ticket_text}

Similar past tickets:
{block}

Return JSON only."""

    try:
        data = await ollama_chat_json(SYSTEM, user)
    except Exception as e:
        logger.warning("Reasoning LLM failed, using safe fallback: %s", e)
        return "Escalate to human review — automated reasoning unavailable.", 0.25

    res = str(data.get("resolution", "")).strip() or "Escalate to human review."
    conf = data.get("confidence", 0.5)
    try:
        conf_f = float(conf)
    except (TypeError, ValueError):
        conf_f = 0.5
    conf_f = max(0.0, min(1.0, conf_f))
    return res, conf_f
