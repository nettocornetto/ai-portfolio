"""Tests for AML Knowledge Graph service."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200


def test_entity_resolution_merges_duplicates():
    resp = client.post("/resolve", json=[
        {"record_id": "R1", "name": "Ahmad bin Ali", "account_number": "1234567890"},
        {"record_id": "R2", "name": "Ahmad bin Ali", "account_number": "1234567890"},  # duplicate
        {"record_id": "R3", "name": "Siti Norbaya", "account_number": "9876543210"},
    ])
    assert resp.status_code == 200
    data = resp.json()
    assert data["record_count"] == 3
    # R1 and R2 should resolve to same entity
    assert data["entity_count"] < 3


def test_detect_smurfing():
    base = datetime(2024, 1, 1, 10, 0)
    transactions = [
        {
            "tx_id": f"TX{i}",
            "sender_account": f"ACC_SENDER_{i}",
            "receiver_account": "ACC_RECEIVER",
            "amount": 9500.0,   # below $10k threshold
            "currency": "USD",
            "timestamp": (base + timedelta(hours=i)).isoformat(),
            "tx_type": "WIRE",
        }
        for i in range(4)
    ]
    accounts = [
        {"account_id": f"ACC_SENDER_{i}", "entity_id": f"E{i}", "country": "US"}
        for i in range(4)
    ] + [{"account_id": "ACC_RECEIVER", "entity_id": "E_RECV", "country": "US"}]

    resp = client.post("/graph/detect", json={
        "accounts": accounts,
        "transactions": transactions,
    })
    assert resp.status_code == 200
    data = resp.json()
    patterns = [a["pattern"] for a in data["alerts"]]
    assert "SMURFING" in patterns
