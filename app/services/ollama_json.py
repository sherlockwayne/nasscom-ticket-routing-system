import json
import logging
import re
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


async def ollama_chat_json(system: str, user: str, max_retries: int = 2) -> dict[str, Any]:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.1},
    }
    last_err: str | None = None
    for attempt in range(max_retries + 1):
        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
                r = await client.post(url, json=payload)
                r.raise_for_status()
                data = r.json()
        except Exception as e:
            last_err = str(e)
            if attempt == max_retries:
                logger.warning("Ollama request failed after %s attempts: %s", attempt + 1, e)
            continue
        content = (data.get("message") or {}).get("content") or ""
        parsed = _extract_json_object(content)
        if parsed is not None:
            return parsed
        last_err = "Could not parse JSON from model output"
        logger.warning("Ollama JSON parse failed attempt %s: %s", attempt, content[:500])
    raise RuntimeError(last_err or "Ollama JSON failed")
