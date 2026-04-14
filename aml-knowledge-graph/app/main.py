"""
AML Knowledge Graph — FastAPI entry point.

Endpoints
─────────
POST /resolve          Submit raw records → get resolved entities
POST /graph/build      Submit accounts + transactions → get knowledge graph
POST /graph/detect     Build graph AND run all AML detectors → get alerts
GET  /health
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .aml_detector import run_all_detectors
from .entity_resolution import RawRecord, resolve_entities
from .graph_builder import Account, Transaction, build_transaction_graph, graph_to_dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AML Knowledge Graph service starting")
    yield


app = FastAPI(
    title="AML Knowledge Graph",
    description="Entity resolution and graph-based money laundering detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class RawRecordIn(BaseModel):
    record_id: str
    name: str
    account_number: str
    address: str | None = None
    date_of_birth: str | None = None


class AccountIn(BaseModel):
    account_id: str
    entity_id: str
    account_type: str = "CURRENT"
    country: str = "MY"


class TransactionIn(BaseModel):
    tx_id: str
    sender_account: str
    receiver_account: str
    amount: float
    currency: str = "MYR"
    timestamp: datetime
    tx_type: str = "WIRE"


class GraphRequest(BaseModel):
    accounts: list[AccountIn]
    transactions: list[TransactionIn]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/resolve")
def resolve(records: list[RawRecordIn]):
    """Deduplicate raw records into canonical entities."""
    raw = [
        RawRecord(
            record_id=r.record_id,
            name=r.name,
            account_number=r.account_number,
            address=r.address,
            date_of_birth=r.date_of_birth,
        )
        for r in records
    ]
    entities = resolve_entities(raw)
    return {
        "entity_count": len(entities),
        "record_count": len(records),
        "entities": [
            {
                "entity_id": e.entity_id,
                "canonical_name": e.canonical_name,
                "record_ids": e.record_ids,
                "confidence": e.confidence,
            }
            for e in entities
        ],
    }


@app.post("/graph/build")
def build_graph(req: GraphRequest):
    """Build and return the transaction knowledge graph."""
    accounts = [Account(**a.model_dump()) for a in req.accounts]
    transactions = [
        Transaction(
            tx_id=t.tx_id,
            sender_account=t.sender_account,
            receiver_account=t.receiver_account,
            amount=t.amount,
            currency=t.currency,
            timestamp=t.timestamp,
            tx_type=t.tx_type,
        )
        for t in req.transactions
    ]
    G = build_transaction_graph(accounts, transactions)
    return graph_to_dict(G)


@app.post("/graph/detect")
def detect(req: GraphRequest):
    """Build graph and run all AML detectors. Returns alerts ranked by risk score."""
    accounts = [Account(**a.model_dump()) for a in req.accounts]
    transactions = [
        Transaction(
            tx_id=t.tx_id,
            sender_account=t.sender_account,
            receiver_account=t.receiver_account,
            amount=t.amount,
            currency=t.currency,
            timestamp=t.timestamp,
            tx_type=t.tx_type,
        )
        for t in req.transactions
    ]
    G = build_transaction_graph(accounts, transactions)
    alerts = run_all_detectors(G)

    return {
        "alert_count": len(alerts),
        "graph_summary": graph_to_dict(G)["summary"],
        "alerts": [
            {
                "alert_id": a.alert_id,
                "pattern": a.pattern,
                "risk_score": a.risk_score,
                "accounts_involved": a.accounts_involved,
                "explanation": a.explanation,
                "metadata": a.metadata,
            }
            for a in alerts
        ],
    }
