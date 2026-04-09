import logging

from app.config import settings
from app.models.schemas import ProcessResponse, SimilarTicket, TicketAction
from app.services.classify import classify_ticket
from app.services.decide import decide_action
from app.services.execute import execute_action
from app.services.reason import reason_ticket
from app.services.retrieve import retrieve_similar

logger = logging.getLogger(__name__)


def _automation_flag(similar: list[SimilarTicket], category: str | None) -> bool:
    if len(similar) < settings.repeat_min_topk_same_category:
        return False
    if similar[0].score < settings.repeat_sim_threshold:
        return False
    cat = category or ""
    same = sum(1 for s in similar if s.category_mapped == cat)
    return same >= settings.repeat_min_topk_same_category


async def run_pipeline(ticket_text: str) -> ProcessResponse:
    logs: list[str] = []
    logs.append("1. Starting pipeline (RUNNING).")

    category, cls_conf, hint = await classify_ticket(ticket_text)
    logs.append(f"2. Classified as {category} (confidence={cls_conf:.2f}).")

    use_filter = cls_conf >= settings.classify_confidence_for_category_filter
    similar = retrieve_similar(
        ticket_text,
        category=category,
        use_category_filter=use_filter,
        top_k=settings.retrieval_top_k,
    )
    logs.append(f"3. Retrieved {len(similar)} similar tickets (category_filter={use_filter}).")

    resolution, reason_conf = await reason_ticket(ticket_text, category, similar)
    logs.append(f"4. Resolution draft ready (confidence={reason_conf:.2f}).")

    action = decide_action(reason_conf)
    logs.append(f"5. Decision: {action.value}.")

    execute_action(action, resolution, ticket_text, category)
    logs.append("6. Execution layer logged (simulated tools).")

    auto = _automation_flag(similar, category)
    if auto:
        logs.append("7. Repeated-issue signal: suggest automation.")
    else:
        logs.append("7. Automation suggestion: not triggered.")

    return ProcessResponse(
        ticket=ticket_text,
        category=category,
        classification_confidence=cls_conf,
        similar_tickets=similar,
        resolution=resolution,
        confidence=reason_conf,
        action=action,
        status="DONE",
        step_logs=logs,
        suggest_automation=auto,
        rule_hint_category=hint,
    )
