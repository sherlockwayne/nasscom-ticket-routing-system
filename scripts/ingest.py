"""
Load Kaggle CSV from ./data or Hugging Face mirror, embed, upsert to MongoDB.

Usage (from project root):
  python scripts/ingest.py --source hf
  python scripts/ingest.py --source csv --path data/dataset.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from pymongo import MongoClient, ReplaceOne

from app.category_rules import map_queue_to_category_hint
from app.config import settings
from app.embedder import encode_texts

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("ingest")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower_map = {c.lower().replace(" ", "_"): c for c in df.columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n in lower_map:
                return lower_map[n]
        return None

    col_subject = pick("subject", "subjet")
    col_body = pick("body", "message", "description")
    col_answer = pick("answer", "response", "resolution")
    col_queue = pick("queue", "department", "queue_name")
    col_priority = pick("priority")
    col_lang = pick("language", "lang")

    tag_cols = [c for c in df.columns if re.match(r"^tag[-_]?\d+$", c, re.I)]

    out = pd.DataFrame()
    out["subject"] = df[col_subject].astype(str) if col_subject else ""
    out["body"] = df[col_body].astype(str) if col_body else ""
    out["answer"] = df[col_answer].astype(str) if col_answer else ""
    out["queue_raw"] = df[col_queue].astype(str) if col_queue else ""
    out["priority"] = df[col_priority].astype(str) if col_priority else ""
    out["language"] = df[col_lang].astype(str) if col_lang else ""

    if tag_cols:
        def _join_tags(row: pd.Series) -> str:
            parts: list[str] = []
            for v in row:
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    continue
                parts.append(str(v).strip())
            return " ".join(p for p in parts if p)

        out["tags"] = df[tag_cols].apply(_join_tags, axis=1)
    else:
        out["tags"] = ""

    out["ticket_id"] = [f"row-{i}" for i in range(len(out))]

    if "id" in lower_map:
        oid = df[lower_map["id"]]
        out["ticket_id"] = oid.astype(str).where(oid.notna(), out["ticket_id"])

    return out


def _filter_english(df: pd.DataFrame) -> pd.DataFrame:
    def is_en(x: str) -> bool:
        s = str(x).strip().lower()
        return s in ("en", "english", "en_us", "en-us")

    if "language" not in df.columns:
        return df
    m = df["language"].map(is_en)
    kept = df[m].reset_index(drop=True)
    logger.info("English filter: %s -> %s rows", len(df), len(kept))
    return kept


def _load_hf(max_rows: int) -> pd.DataFrame:
    from datasets import load_dataset

    logger.info("Loading Hugging Face dataset Tobi-Bueck/customer-support-tickets ...")
    ds = load_dataset("Tobi-Bueck/customer-support-tickets", split="train")
    df = ds.to_pandas()
    if max_rows and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)
    return _normalize_columns(df)


def _load_csv(path: Path, max_rows: int) -> pd.DataFrame:
    logger.info("Loading CSV %s ...", path)
    df = pd.read_csv(path, low_memory=False)
    if max_rows and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)
    return _normalize_columns(df)


def _maybe_load_local_csv(max_rows: int) -> pd.DataFrame | None:
    data_dir = ROOT / "data"
    if not data_dir.is_dir():
        return None
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        return None
    return _load_csv(csvs[0], max_rows)


def ingest(rows: pd.DataFrame) -> None:
    rows = _filter_english(rows).reset_index(drop=True)
    texts: list[str] = []
    categories: list[str] = []
    for pos in range(len(rows)):
        r = rows.iloc[pos]
        sub = str(r.get("subject", ""))
        body = str(r.get("body", ""))
        tags = str(r.get("tags", ""))
        q = str(r.get("queue_raw", ""))
        cat = map_queue_to_category_hint(q, sub, body, tags)
        categories.append(cat)
        t = f"{sub}\n{body}".strip()
        if not t:
            t = sub or body or "empty"
        texts.append(t[:8000])

    logger.info("Embedding %s tickets ...", len(texts))
    emb = encode_texts(texts, batch_size=32)

    client = MongoClient(settings.mongo_uri)
    coll = client[settings.mongo_db][settings.mongo_collection]
    coll.create_index("ticket_id", unique=True)

    bulk: list[ReplaceOne] = []
    for pos in range(len(rows)):
        r = rows.iloc[pos]
        vec = emb[pos].astype(float)
        doc = {
            "ticket_id": r["ticket_id"],
            "subject": str(r.get("subject", ""))[:2000],
            "body": str(r.get("body", ""))[:20000],
            "answer": str(r.get("answer", ""))[:20000],
            "priority": str(r.get("priority", ""))[:100],
            "queue_raw": str(r.get("queue_raw", ""))[:500],
            "language": str(r.get("language", ""))[:50],
            "category_mapped": categories[pos],
            "text_for_embed": texts[pos],
            "embedding": vec.tolist(),
        }
        bulk.append(ReplaceOne({"ticket_id": doc["ticket_id"]}, doc, upsert=True))
        if len(bulk) >= 500:
            coll.bulk_write(bulk, ordered=False)
            bulk.clear()
    if bulk:
        coll.bulk_write(bulk, ordered=False)
    client.close()
    logger.info("Upserted %s documents into %s.%s", len(rows), settings.mongo_db, settings.mongo_collection)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "hf", "csv"], default="auto")
    ap.add_argument("--path", type=Path, default=None, help="CSV path when source=csv")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = use settings.max_ingest_rows")
    args = ap.parse_args()
    max_rows = args.max_rows or settings.max_ingest_rows

    if args.source == "hf":
        df = _load_hf(max_rows)
    elif args.source == "csv":
        if not args.path or not args.path.is_file():
            raise SystemExit("Provide --path to an existing CSV file.")
        df = _load_csv(args.path, max_rows)
    else:
        local = _maybe_load_local_csv(max_rows)
        if local is not None:
            df = local
        else:
            logger.info("No CSV in data/; falling back to Hugging Face.")
            df = _load_hf(max_rows)

    ingest(df)
    meta = {"rows_ingested": len(df), "db": settings.mongo_db, "collection": settings.mongo_collection}
    (ROOT / "data" / ".ingest_meta.json").parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / ".ingest_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Done. Wrote data/.ingest_meta.json")


if __name__ == "__main__":
    main()
