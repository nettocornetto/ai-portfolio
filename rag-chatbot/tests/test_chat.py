"""Unit tests for the RAG Chatbot — run with: pytest tests/ -v"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@pytest.fixture
def client():
    # Patch LLM and vector store so tests run without an API key
    with (
        patch("app.rag_pipeline.build_rag_chain") as mock_chain,
        patch("app.vector_store.get_vector_store"),
    ):
        mock_chain.return_value = MagicMock(
            invoke=lambda q: {
                "answer": "Test answer",
                "source_documents": [{"content": "Test chunk", "metadata": {}}],
            }
        )
        from app.main import app
        yield TestClient(app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_empty_question(client):
    resp = client.post("/chat", json={"question": "  "})
    assert resp.status_code == 400


def test_chat_returns_answer(client):
    resp = client.post("/chat", json={"question": "How do I reset my password?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body
    assert "source_documents" in body
    assert "latency_ms" in body
