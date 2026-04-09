from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "ticket_routing"
    mongo_collection: str = "support_tickets"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    auto_resolve_threshold: float = 0.8
    suggest_threshold: float = 0.5
    retrieval_top_k: int = 3
    classify_confidence_for_category_filter: float = 0.8

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    repeat_sim_threshold: float = 0.8
    repeat_min_topk_same_category: int = 2

    max_ingest_rows: int = 12000

    llm_timeout_seconds: float = 120.0


settings = Settings()
