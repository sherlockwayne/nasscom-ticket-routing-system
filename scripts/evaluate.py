"""
Offline evaluation: classification F1 vs Mongo labels, resolution embedding similarity, optional LLM judge.

Usage (from project root, after ingest):
  python scripts/evaluate.py --sample 60 --judge-samples 0
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from pymongo import MongoClient
from sklearn.metrics import accuracy_score, f1_score

from app.category_rules import CATEGORIES
from app.config import settings
from app.embedder import encode_one
from app.pipeline import run_pipeline
from app.services.classify import classify_ticket
from app.services.ollama_json import ollama_chat_json

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("evaluate")


def _sample_docs(n: int) -> list[dict]:
    client = MongoClient(settings.mongo_uri)
    coll = client[settings.mongo_db][settings.mongo_collection]
    total = coll.estimated_document_count()
    if total == 0:
        client.close()
        raise SystemExit("Mongo collection empty — run scripts/ingest.py first.")
    size = min(n, total)
    docs = list(coll.aggregate([{"$sample": {"size": size}}]))
    client.close()
    return docs


async def _classify_batch(texts: list[str]) -> list[str]:
    out: list[str] = []
    for t in texts:
        cat, _, _ = await classify_ticket(t)
        out.append(cat)
    return out


async def _llm_judge(ticket: str, resolution: str, gold_answer: str) -> float:
    system = "You evaluate IT support suggestions. Respond JSON only: {\"score\": <1-5 int>}"
    user = f"""Ticket:
{ticket}

Suggested resolution:
{resolution}

Gold agent answer (reference):
{gold_answer[:1500]}

Score 5 if suggestion is actionable and aligned; 1 if harmful or irrelevant."""
    try:
        data = await ollama_chat_json(system, user, max_retries=1)
        s = int(data.get("score", 3))
        return float(max(1, min(5, s)))
    except Exception:
        return float("nan")


async def main_async(args: argparse.Namespace) -> None:
    docs = _sample_docs(args.sample)
    texts = []
    truths = []
    answers = []
    for d in docs:
        sub = str(d.get("subject", ""))
        body = str(d.get("body", ""))
        texts.append(f"{sub}\n{body}".strip() or sub or body)
        truths.append(str(d.get("category_mapped", "")))
        answers.append(str(d.get("answer", "")))

    logger.info("Classifying %s tickets (Ollama)...", len(texts))
    preds = await _classify_batch(texts)

    # Drop unknown truth labels for metric
    idx = [i for i, y in enumerate(truths) if y in CATEGORIES]
    y_true = [truths[i] for i in idx]
    y_pred = [preds[i] for i in idx]
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=CATEGORIES, zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", labels=CATEGORIES, zero_division=0)

    logger.info("Classification accuracy (vs rule-mapped Mongo labels): %.4f", acc)
    logger.info("Classification macro-F1: %.4f", f1_macro)
    logger.info("Classification weighted-F1: %.4f", f1_weighted)

    m_res = min(args.resolution_samples, len(idx))
    pr_results: list | None = None
    if m_res <= 0:
        logger.info("Skipping resolution similarity (--resolution-samples=0).")
        sims: list[float] = []
    else:
        logger.info("Running full pipeline on %s tickets for resolution similarity...", m_res)
        sims = []
        pr_results = []
        for j in range(m_res):
            i = idx[j]
            pr = await run_pipeline(texts[i])
            pr_results.append((i, pr))
            res_text = pr.resolution or ""
            gold = answers[i]
            if not res_text or not gold:
                continue
            a = encode_one(res_text[:4000])
            b = encode_one(gold[:4000])
            sims.append(float(np.dot(a, b)))
        if sims:
            logger.info("Mean cosine similarity(resolution, gold answer): %.4f", float(np.mean(sims)))

    if args.judge_samples > 0 and pr_results:
        k = min(args.judge_samples, len(pr_results))
        scores: list[float] = []
        for j in range(k):
            i, pr = pr_results[j]
            sc = await _llm_judge(texts[i], pr.resolution or "", answers[i])
            scores.append(sc)
        scores_arr = np.asarray(scores, dtype=np.float64)
        scores_arr = scores_arr[~np.isnan(scores_arr)]
        if len(scores_arr):
            logger.info("LLM-judge mean score (1-5): %.4f", float(np.mean(scores_arr)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=80, help="Mongo sample size for classification eval")
    ap.add_argument("--resolution-samples", type=int, default=25, help="Full pipeline runs for similarity")
    ap.add_argument("--judge-samples", type=int, default=0, help="LLM-as-judge count (0=skip)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
