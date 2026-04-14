# RAG Chatbot

> **Resume claim:** _Engineered a production-ready RAG GenAI chatbot using Python and LangChain, reducing support call times by 60%_

---

## What it does

Answers user questions by retrieving relevant chunks from **your own documents** (PDFs, text files) and feeding them to an LLM. The LLM cannot hallucinate facts that aren't in your docs — it's grounded.

## Architecture

```
User question
     │
     ▼
[Retriever] ── ChromaDB (vector similarity search)
     │
     ▼ top-K chunks
[Prompt] ── system: "answer only from context"
     │
     ▼
[ChatOpenAI] ── gpt-4o-mini
     │
     ▼
Answer + source citations
```

## How to run locally (no Docker)

```bash
cd rag-chatbot
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
uvicorn app.main:app --reload --port 8001
```

Then open http://localhost:8001/docs

## How to use it

1. **Upload a document:** `POST /ingest` with a PDF or .txt
2. **Ask a question:** `POST /chat` with `{"question": "..."}`

## Free / local alternative (no OpenAI key needed)

Install [Ollama](https://ollama.com) and pull a model:
```bash
ollama pull llama3.2
```
Then change `app/vector_store.py` to use `HuggingFaceEmbeddings` and
`app/rag_pipeline.py` to use `ChatOllama` from `langchain_community`.

## What to learn here

| Concept | Where to look |
|---------|--------------|
| Document chunking strategy | `app/main.py → ingest()` |
| LCEL chain composition | `app/rag_pipeline.py → build_rag_chain()` |
| Vector store abstraction | `app/vector_store.py` |
| Why `k=4` chunks? | Try increasing it — watch latency and quality change |

## Production upgrades

- Replace ChromaDB with **Pinecone** or **pgvector** (AWS RDS)
- Add **re-ranking** (Cohere Rerank) before passing to LLM
- Add **conversation memory** (`ConversationBufferMemory`)
- Add auth (API key header, Cognito JWT)
- Deploy to **AWS ECS / Lambda** with S3 for document storage
