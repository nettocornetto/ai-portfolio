"""
Vector store management — wraps ChromaDB via LangChain.

Why ChromaDB?
  - Runs fully in-process (no separate server needed locally)
  - Persists to disk so documents survive container restarts
  - Swap for Pinecone/Weaviate/pgvector in prod by changing this file only
"""

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .config import settings

logger = logging.getLogger(__name__)


def get_embeddings() -> OpenAIEmbeddings:
    """Return the embedding model.  Swap to HuggingFaceEmbeddings for free local embeddings."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=settings.openai_api_key,
    )


def get_vector_store() -> Chroma:
    """Return a persistent Chroma vector store, creating it if it does not exist."""
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def add_documents(docs: list[Document]) -> int:
    """Upsert documents into the vector store.  Returns the count added."""
    store = get_vector_store()
    store.add_documents(docs)
    logger.info("Added %d document chunks to vector store", len(docs))
    return len(docs)


def get_retriever():
    """Return a LangChain retriever ready for use in a chain."""
    store = get_vector_store()
    return store.as_retriever(search_kwargs={"k": settings.retriever_k})
