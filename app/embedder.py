import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    logger.info("Loading embedding model %s ...", settings.embedding_model)
    return SentenceTransformer(settings.embedding_model)


def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    model = get_model()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 200,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def encode_one(text: str) -> np.ndarray:
    return encode_texts([text])[0]
