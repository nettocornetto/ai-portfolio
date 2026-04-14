# AI Engineering Portfolio — Production Monorepo

A hands-on, deployable showcase of four production AI/data engineering systems.
Each service is independently containerised and wired together via `docker-compose`.

---

## Architecture Overview

```
ai-portfolio/
├── rag-chatbot/          # Python · LangChain · FastAPI · ChromaDB
├── aml-knowledge-graph/  # Python · NetworkX · FastAPI  (Quantexa-equivalent concepts)
├── llm-guardrails/       # Python · FastAPI · Docker microservice
├── batch-pipeline/       # PySpark · Delta-format output  (Databricks-compatible jobs)
└── docker-compose.yml    # One command to run everything
```

---

## Services

| # | Service | Stack | Resume Claim |
|---|---------|-------|-------------|
| 1 | [RAG Chatbot](./rag-chatbot) | Python, LangChain, FastAPI, ChromaDB | Reduced support call times by 60% |
| 2 | [AML Knowledge Graph](./aml-knowledge-graph) | Python, NetworkX, FastAPI | Entity resolution · money laundering detection |
| 3 | [LLM Guardrails](./llm-guardrails) | Python, FastAPI, Docker | Containerised LLM validation microservice |
| 4 | [Batch Pipeline](./batch-pipeline) | PySpark, Delta Lake | Automated batch data pipelines |

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone https://github.com/YOUR_USERNAME/ai-portfolio.git
cd ai-portfolio

# 2. Copy and fill in environment variables
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY (or use Ollama locally, see rag-chatbot/README.md)

# 3. Run everything
docker compose up --build

# 4. Open the API docs
# RAG Chatbot       → http://localhost:8001/docs
# AML Graph         → http://localhost:8002/docs
# LLM Guardrails    → http://localhost:8003/docs
# Batch Pipeline UI → docker compose run batch-pipeline python jobs/pipeline.py
```

---

## Running Services Individually

```bash
# RAG Chatbot only
cd rag-chatbot && docker build -t rag-chatbot . && docker run -p 8001:8001 --env-file ../.env rag-chatbot

# AML Knowledge Graph
cd aml-knowledge-graph && docker build -t aml-graph . && docker run -p 8002:8002 aml-graph

# LLM Guardrails
cd llm-guardrails && docker build -t llm-guardrails . && docker run -p 8003:8003 --env-file ../.env llm-guardrails

# Batch Pipeline (PySpark job)
cd batch-pipeline && pip install -r requirements.txt && python jobs/pipeline.py
```

---

## CI/CD

GitHub Actions runs on every push to `main`:
- Lints all Python with `ruff`
- Builds all Docker images
- Runs unit tests for each service

See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Environment Variables

| Variable | Used By | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | rag-chatbot, llm-guardrails | Your OpenAI key |
| `LLM_MODEL` | rag-chatbot | e.g. `gpt-4o-mini` (default) |
| `GUARDRAILS_STRICT` | llm-guardrails | `true` / `false` |
| `PIPELINE_INPUT_PATH` | batch-pipeline | Local or S3 path |
| `PIPELINE_OUTPUT_PATH` | batch-pipeline | Local or S3 path |

---

## Learning Path

Each service's `README.md` has:
- **What it does** (concept)
- **How it works** (architecture decision)
- **What to tweak** (guided exercises)
- **How to extend it** (production upgrade ideas)
