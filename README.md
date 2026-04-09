# AI Ticket Routing Demo

**Repository:** [github.com/sherlockwayne/nasscom-ticket-routing-system](https://github.com/sherlockwayne/nasscom-ticket-routing-system)

Hackathon-style demo: **Gradio** talks to a **FastAPI** backend that runs an **Ollama** LLM for classification and resolution drafting, stores **sentence-transformer embeddings** in **MongoDB**, and retrieves similar past tickets with **cosine similarity** (top‑k).

**Data:** [Multilingual customer support tickets on Kaggle](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) — same corpus on [Hugging Face](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (no Kaggle API key required for ingest).

## What runs where

| Component | Role |
|-----------|------|
| **MongoDB** | Stores ticket fields + embedding vectors for RAG |
| **Ollama** | JSON structured outputs for classify + reason steps |
| **FastAPI** | `POST /process` orchestrates the pipeline |
| **Gradio** | Simple UI; calls the API over HTTP |

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| **Python** | 3.11+ (tested on 3.13) |
| **MongoDB** | Local instance; default `mongodb://localhost:27017` |
| **Ollama** | [Install Ollama](https://ollama.com/), then e.g. `ollama pull llama3.2` (must match `OLLAMA_MODEL` in `.env`) |
| **Disk / RAM** | First ingest downloads HF + embedding model; LLM size depends on Ollama model |

## Clone and install

**Windows (PowerShell):**

```powershell
git clone https://github.com/sherlockwayne/nasscom-ticket-routing-system.git
cd nasscom-ticket-routing-system
python -m venv .venv
.\.venv\Scripts\pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux:**

```bash
git clone https://github.com/sherlockwayne/nasscom-ticket-routing-system.git
cd nasscom-ticket-routing-system
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` if your Mongo URL, Ollama host, or model name differ.

### Environment variables (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `MONGO_URI` | `mongodb://localhost:27017` | Mongo connection string |
| `MONGO_DB` | `ticket_routing` | Database name |
| `MONGO_COLLECTION` | `support_tickets` | Collection for ingested tickets |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API |
| `OLLAMA_MODEL` | `llama3.2` | Model name (`ollama pull …`) |
| `AUTO_RESOLVE_THRESHOLD` | `0.8` | Reasoning confidence ≥ this → `AUTO_RESOLVE` |
| `SUGGEST_THRESHOLD` | `0.5` | ≥ this → `SUGGEST`, else `ESCALATE` |
| `CLASSIFY_CONFIDENCE_FOR_CATEGORY_FILTER` | `0.8` | High classify confidence → filter retrieval by category |
| `RETRIEVAL_TOP_K` | `3` | Number of similar tickets returned |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model (HF) |
| `REPEAT_SIM_THRESHOLD` | `0.8` | Top similarity ≥ this (with same-category rule) → `suggest_automation` |
| `REPEAT_MIN_TOPK_SAME_CATEGORY` | `2` | Min neighbors sharing predicted category for automation hint |
| `MAX_INGEST_ROWS` | `12000` | Cap when `--max-rows 0` |
| `FASTAPI_URL` | `http://127.0.0.1:8000` | Used by `gradio_app.py` only |

## 1. Start MongoDB and Ollama

- **MongoDB:** ensure `mongod` is listening (default port **27017**).
- **Ollama:** start the Ollama app/service; verify: `http://localhost:11434/api/tags` responds.

Pull the model you configured:

```bash
ollama pull llama3.2
```

## 2. Ingest data into MongoDB

From the **project root** (with venv activated or using `.\.venv\Scripts\python` on Windows).

**Option A — Hugging Face (recommended, no Kaggle key):**

```powershell
.\.venv\Scripts\python scripts\ingest.py --source hf --max-rows 12000
```

**Option B — Kaggle CSV**

Download the dataset CSV into `data/`, then:

```powershell
.\.venv\Scripts\python scripts\ingest.py --source csv --path data\your_file.csv
```

**Option C — Auto:** first `data/*.csv` wins; otherwise HF.

- `--max-rows 0` uses `MAX_INGEST_ROWS` from `.env`.
- Ingest filters to **English** rows and upserts documents with embeddings.

## 3. Run the API

**Windows:**

```powershell
cd nasscom-ticket-routing-system
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**

```bash
cd nasscom-ticket-routing-system
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **OpenAPI / Swagger:** http://127.0.0.1:8000/docs  
- **Health:** http://127.0.0.1:8000/health (`mongo` + `ollama` should be true for full LLM behavior)

## 4. Run the Gradio UI

Second terminal, same project root:

**Windows:**

```powershell
cd nasscom-ticket-routing-system
$env:FASTAPI_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python gradio_app.py
```

**macOS / Linux:**

```bash
cd nasscom-ticket-routing-system
source .venv/bin/activate
export FASTAPI_URL=http://127.0.0.1:8000
python gradio_app.py
```

Open http://127.0.0.1:7860 — hard-refresh (**Ctrl+F5**) if the UI looks stale.

The first **Route & resolve** after a cold start can take **30–90 seconds** (embedding load + Ollama). Wait for the progress indicator.

## 5. Evaluation (optional)

Requires ingested data in Mongo. Full pipeline + LLM calls can be slow.

```powershell
.\.venv\Scripts\python scripts\evaluate.py --sample 40 --resolution-samples 10 --judge-samples 0
```

## Troubleshooting

| Issue | What to check |
|--------|----------------|
| `health` shows `ollama: false` | Ollama running? Correct port? `ollama pull` for `OLLAMA_MODEL` |
| `mongo: false` | MongoDB started? `MONGO_URI` correct? |
| Gradio shows no output | API running? `FASTAPI_URL` matches. Wait for long requests. |
| Empty / weak “Similar tickets” | Ingest completed? More rows: `--max-rows` or raise `MAX_INGEST_ROWS` |
| `llama3.2` not found | Run `ollama pull llama3.2` or change `OLLAMA_MODEL` to a model you have |

## Project layout

```
nasscom-ticket-routing-system/
  app/                 # FastAPI app, config, pipeline, services
  scripts/ingest.py    # Load HF/CSV → embed → MongoDB
  scripts/evaluate.py  # Optional metrics
  gradio_app.py        # UI
  requirements.txt
  .env.example
```

## Contributing / pushing changes

Upstream remote:

```text
https://github.com/sherlockwayne/nasscom-ticket-routing-system.git
```

```bash
git remote add origin https://github.com/sherlockwayne/nasscom-ticket-routing-system.git   # if needed
git push -u origin main
```

Use SSH (`git@github.com:sherlockwayne/nasscom-ticket-routing-system.git`) if you prefer.

## Security / privacy

- Do **not** commit `.env` or Kaggle API credentials.
- `data/` is gitignored (local CSVs and ingest metadata).

## License

Use and modify for your hackathon / learning; add a `LICENSE` file if you need a formal choice (e.g. MIT).
