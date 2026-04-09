import logging

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient

from app.config import settings
from app.models.schemas import HealthResponse, ProcessRequest, ProcessResponse
from app.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Ticket Routing Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _mongo_ok() -> bool:
    try:
        client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        client.close()
        return True
    except Exception as e:
        logger.warning("Mongo ping failed: %s", e)
        return False


async def _ollama_ok() -> bool:
    try:
        url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(url)
            return r.status_code == 200
    except Exception as e:
        logger.warning("Ollama check failed: %s", e)
        return False


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    m = _mongo_ok()
    o = await _ollama_ok()
    ok = m and o
    detail = f"mongo={'ok' if m else 'down'}, ollama={'ok' if o else 'down'}"
    return HealthResponse(ok=ok, mongo=m, ollama=o, detail=detail)


@app.post("/process", response_model=ProcessResponse)
async def process(req: ProcessRequest) -> ProcessResponse:
    return await run_pipeline(req.ticket.strip())
