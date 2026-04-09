import logging
from typing import Any

import numpy as np
from pymongo import MongoClient

from app.config import settings
from app.embedder import encode_one
from app.models.schemas import SimilarTicket

logger = logging.getLogger(__name__)


def _cosine_topk(query: np.ndarray, rows: list[dict[str, Any]], top_k: int) -> list[SimilarTicket]:
    if not rows:
        return []
    mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    # stored normalized at ingest; query normalized in encode_one
    scores = mat @ query.astype(np.float32)
    idx = np.argsort(-scores)[:top_k]
    out: list[SimilarTicket] = []
    for i in idx:
        r = rows[int(i)]
        body = (r.get("body") or "")[:400]
        out.append(
            SimilarTicket(
                ticket_id=r.get("ticket_id", ""),
                score=float(scores[int(i)]),
                subject=str(r.get("subject") or "")[:200],
                body_snippet=body,
                resolution=str(r.get("answer") or "")[:1500],
                category_mapped=str(r.get("category_mapped") or ""),
            )
        )
    return out


def retrieve_similar(
    ticket_text: str,
    category: str | None,
    use_category_filter: bool,
    top_k: int | None = None,
) -> list[SimilarTicket]:
    k = top_k or settings.retrieval_top_k
    client = MongoClient(settings.mongo_uri)
    try:
        coll = client[settings.mongo_db][settings.mongo_collection]
        q_emb = encode_one(ticket_text)
        flt: dict[str, Any] = {"embedding": {"$exists": True}}
        if use_category_filter and category:
            flt["category_mapped"] = category
        projection = {
            "ticket_id": 1,
            "subject": 1,
            "body": 1,
            "answer": 1,
            "category_mapped": 1,
            "embedding": 1,
            "_id": 0,
        }
        rows = list(coll.find(flt, projection))
        if use_category_filter and category and len(rows) < k:
            rows = list(
                coll.find({"embedding": {"$exists": True}}, projection),
            )
        return _cosine_topk(q_emb, rows, k)
    finally:
        client.close()
