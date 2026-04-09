from app.config import settings
from app.models.schemas import TicketAction


def decide_action(confidence: float) -> TicketAction:
    if confidence >= settings.auto_resolve_threshold:
        return TicketAction.AUTO_RESOLVE
    if confidence >= settings.suggest_threshold:
        return TicketAction.SUGGEST
    return TicketAction.ESCALATE
