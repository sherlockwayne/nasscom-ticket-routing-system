import logging

from app.models.schemas import TicketAction

logger = logging.getLogger(__name__)


def execute_action(action: TicketAction, resolution: str, ticket: str, category: str | None) -> str:
    msg = (
        f"EXECUTE(action={action.value}, category={category!r}, "
        f"ticket_preview={ticket[:120]!r}, resolution_preview={resolution[:200]!r})"
    )
    logger.info(msg)
    if action == TicketAction.AUTO_RESOLVE:
        logger.info("TOOL_SIMULATION: would apply automation / close ticket as resolved.")
    elif action == TicketAction.SUGGEST:
        logger.info("TOOL_SIMULATION: would post suggestion to agent console.")
    else:
        logger.info("TOOL_SIMULATION: would create escalation queue item for human.")
    return msg
