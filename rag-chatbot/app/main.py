"""
RAG Chatbot — FastAPI entry point.

Endpoints
─────────
POST /ingest      Upload a PDF or .txt file → chunked & stored in ChromaDB
POST /chat        Ask a question → LLM-generated answer grounded in your docs
GET  /health      Liveness probe (used by Docker and load balancers)
GET  /docs        Auto-generated Swagger UI (FastAPI built-in)
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from pydantic import BaseModel

from .config import settings
from .rag_pipeline import query
from .vector_store import add_documents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG Chatbot starting — model: %s", settings.llm_model)
    yield
    logger.info("RAG Chatbot shutting down")


app = FastAPI(
    title="RAG Support Chatbot",
    description="LangChain-powered chatbot that answers questions from your uploaded documents.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    model_config = {"json_schema_extra": {"example": {"question": "How do I reset my password?"}}}


class ChatResponse(BaseModel):
    answer: str
    source_documents: list[dict]
    latency_ms: float


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF or .txt and chunk it into the vector store."""
    if file.content_type not in ("application/pdf", "text/plain"):
        raise HTTPException(400, "Only PDF and plain text files are supported.")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    # Load raw document
    if file.content_type == "application/pdf":
        loader = PyPDFLoader(tmp_path)
    else:
        loader = TextLoader(tmp_path)

    raw_docs = loader.load()

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(raw_docs)
    count = add_documents(chunks)

    logger.info("Ingested %s → %d chunks", file.filename, count)
    return IngestResponse(filename=file.filename, chunks_added=count)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Ask a question. The LLM answers using only your ingested documents."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    t0 = time.perf_counter()
    result = query(req.question)
    latency = (time.perf_counter() - t0) * 1000

    return ChatResponse(
        answer=result["answer"],
        source_documents=result["source_documents"],
        latency_ms=round(latency, 1),
    )
