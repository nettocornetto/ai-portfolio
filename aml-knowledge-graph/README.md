# AML Knowledge Graph

> **Resume claim:** _Spearheaded entity resolution and knowledge graph development using Scala and Quantexa to detect money laundering activities for regional financial institutions_

---

## What it does

Resolves duplicate financial records into canonical entities, builds a transaction knowledge graph, and runs graph-algorithm-based AML detection rules — all the core concepts from Quantexa, implemented in open-source Python.

## Why Python instead of Scala/Quantexa?

Quantexa is a proprietary enterprise platform licensed to financial institutions — you can't run it locally.  This service implements **the same intellectual concepts**:

| Quantexa concept | This service |
|----------------|-------------|
| Entity resolution engine | `entity_resolution.py` — blocking + Jaro-Winkler + union-find |
| Quantexa graph | `graph_builder.py` — NetworkX DiGraph |
| Network scoring | `aml_detector.py` — smurfing, cycles, fan-out |
| Quantexa UI alerts | `GET /graph/detect` → ranked alert list |

## AML Patterns Detected

```
SMURFING     — many small txs just below the $10k reporting threshold
ROUND_TRIP   — cycle: A→B→C→A (layering funds)
FAN_OUT      — one account rapidly distributes to many (integration)
```

## Running locally

```bash
cd aml-knowledge-graph
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8002
```

Open http://localhost:8002/docs and try `POST /graph/detect`.

## Example payload for /graph/detect

```json
{
  "accounts": [
    {"account_id": "ACC_001", "entity_id": "E001", "country": "MY"},
    {"account_id": "ACC_002", "entity_id": "E002", "country": "MY"},
    {"account_id": "ACC_003", "entity_id": "E003", "country": "MY"}
  ],
  "transactions": [
    {"tx_id": "T1", "sender_account": "ACC_001", "receiver_account": "ACC_002",
     "amount": 9500, "currency": "MYR", "timestamp": "2024-01-01T10:00:00", "tx_type": "CASH"},
    {"tx_id": "T2", "sender_account": "ACC_001", "receiver_account": "ACC_002",
     "amount": 9800, "currency": "MYR", "timestamp": "2024-01-01T12:00:00", "tx_type": "CASH"},
    {"tx_id": "T3", "sender_account": "ACC_001", "receiver_account": "ACC_002",
     "amount": 9700, "currency": "MYR", "timestamp": "2024-01-01T14:00:00", "tx_type": "CASH"},
    {"tx_id": "T4", "sender_account": "ACC_001", "receiver_account": "ACC_002",
     "amount": 9600, "currency": "MYR", "timestamp": "2024-01-01T16:00:00", "tx_type": "CASH"}
  ]
}
```

Expected result: **SMURFING alert** on ACC_002.

## What to learn here

| Concept | Where to look |
|---------|--------------|
| Blocking strategy | `entity_resolution.py → _blocking_key()` |
| Jaro-Winkler similarity | `entity_resolution.py → _jaro_winkler()` |
| Union-Find (disjoint set) | `entity_resolution.py → resolve_entities()` |
| Cycle detection in graphs | `aml_detector.py → detect_cycles()` — Johnson's algorithm |
| Window-based detection | `aml_detector.py → detect_smurfing()` |

## Production upgrades

- Replace NetworkX with **Neo4j** for billion-edge scale + Cypher queries
- Add **Scala/Spark GraphFrames** for distributed graph computation
- Integrate with **SWIFT gpi** or **MAS SWIFT** transaction feeds
- Add **ML-based anomaly scoring** using Graph Neural Networks (PyTorch Geometric)
- Persist alerts to **PostgreSQL** and build a case management UI
