import logging

from app.category_rules import CATEGORIES, map_queue_to_category_hint
from app.services.ollama_json import ollama_chat_json

logger = logging.getLogger(__name__)


SYSTEM = """You are an IT support triage model. Classify the ticket into exactly one category.
Respond with JSON only, no markdown, no extra keys.
Schema: {"category": "<one of the allowed>", "confidence": <number between 0 and 1>}
"""


async def classify_ticket(ticket_text: str) -> tuple[str, float, str]:
    hint = map_queue_to_category_hint("", "", ticket_text, "")
    allowed = ", ".join(CATEGORIES)
    user = f"""Allowed categories: {allowed}

Rule-based hint (may be wrong): {hint}

Ticket:
{ticket_text}

Return JSON only."""

    try:
        data = await ollama_chat_json(SYSTEM, user)
    except Exception as e:
        logger.warning("Classification LLM failed, using rule hint: %s", e)
        return hint, 0.35, hint

    cat = str(data.get("category", "")).strip()
    conf = data.get("confidence", 0.5)
    try:
        conf_f = float(conf)
    except (TypeError, ValueError):
        conf_f = 0.5
    conf_f = max(0.0, min(1.0, conf_f))

    if cat not in CATEGORIES:
        # fuzzy fix: find closest substring
        for c in CATEGORIES:
            if c.lower() in cat.lower() or cat.lower() in c.lower():
                cat = c
                break
        else:
            cat = hint
            conf_f = min(conf_f, 0.55)

    return cat, conf_f, hint
