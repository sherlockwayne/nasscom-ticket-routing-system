"""
Gradio UI for ticket routing demo. Run API separately: uvicorn app.main:app --reload
"""

from __future__ import annotations

import json
import os
import textwrap
import traceback

import gradio as gr
import httpx
from pydantic import BaseModel

FASTAPI_URL = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000")


class Similar(BaseModel):
    ticket_id: str | int = ""
    score: float = 0.0
    subject: str = ""
    body_snippet: str = ""
    resolution: str = ""
    category_mapped: str = ""


def process_ticket(ticket: str) -> tuple[str, str, str, str, str]:
    ticket = (ticket or "").strip()
    if not ticket:
        return "", "", "", "", "Enter a ticket description."

    try:
        with httpx.Client(timeout=180.0) as client:
            r = client.post(f"{FASTAPI_URL.rstrip('/')}/process", json={"ticket": ticket})
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        return (
            "",
            "",
            "",
            "",
            f"API error: {e}\nIs FastAPI running at {FASTAPI_URL}?",
        )

    cat = data.get("category") or ""
    cls_c = data.get("classification_confidence")
    cls_s = f"{cls_c:.2f}" if isinstance(cls_c, (int, float)) else str(cls_c)

    sims = data.get("similar_tickets") or []
    sim_lines: list[str] = []
    for s in sims:
        try:
            m = Similar.model_validate(s)
        except Exception:
            sim_lines.append(str(s))
            continue
        sim_lines.append(
            f"- score={m.score:.3f} | corpus_cat={m.category_mapped}\n"
            f"  subject: {m.subject}\n"
            f"  past resolution (snippet): {textwrap.shorten(m.resolution, width=400)}"
        )
    sim_block = "\n\n".join(sim_lines) if sim_lines else "(none)"

    res = data.get("resolution") or ""
    conf = data.get("confidence")
    conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf)
    action = data.get("action") or ""
    auto = data.get("suggest_automation")
    logs = "\n".join(data.get("step_logs") or [])

    summary = (
        f"Category: {cat} (classifier conf: {cls_s})\n"
        f"Resolution conf: {conf_s}\n"
        f"Action: {action}\n"
        f"Suggest automation: {auto}\n"
        f"Rule hint: {data.get('rule_hint_category')}"
    )
    detail_logs = logs
    raw = json.dumps(data, indent=2, ensure_ascii=False)
    return summary, sim_block, res, raw, detail_logs


def process_ticket_safe(ticket: str) -> tuple[str, str, str, str, str]:
    """Gradio 6.x is more reliable when outputs are plain Textbox values."""
    try:
        return process_ticket(ticket)
    except Exception as e:
        tb = traceback.format_exc()
        err = f"{e}\n\n{tb}"
        return err, err, err, err, err


with gr.Blocks(title="IT Ticket Routing Demo") as demo:
    gr.Markdown(
        "# IT Ticket Routing Demo\n"
        "Calls FastAPI `POST /process` (Mongo + Ollama + embeddings). "
        "The first run can take 30–90s while the LLM responds — wait for the progress indicator."
    )
    ticket_in = gr.Textbox(label="Ticket text", lines=4, placeholder="Describe the issue...")
    go = gr.Button("Route & resolve", variant="primary")
    out_summary = gr.Textbox(label="Summary", lines=6)
    out_similar = gr.Textbox(label="Similar tickets", lines=12)
    out_resolution = gr.Textbox(label="Suggested resolution", lines=8)
    out_raw = gr.Textbox(label="Raw JSON", lines=14)
    out_logs = gr.Textbox(label="Step logs", lines=10)

    go.click(
        process_ticket_safe,
        inputs=ticket_in,
        outputs=[out_summary, out_similar, out_resolution, out_raw, out_logs],
        show_progress="full",
    )
    ticket_in.submit(
        process_ticket_safe,
        inputs=ticket_in,
        outputs=[out_summary, out_similar, out_resolution, out_raw, out_logs],
        show_progress="full",
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2)
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
