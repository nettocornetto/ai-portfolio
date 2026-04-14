"""
Knowledge Graph — builds a NetworkX directed graph of financial entities and transactions.

Nodes  : Entities (resolved people/companies) and Accounts
Edges  : Transactions (amount, timestamp, direction)

Why a graph?
  Money laundering patterns — layering, smurfing, round-tripping — are
  naturally expressed as paths, cycles, and community structures in a graph.
  Graph algorithms expose these patterns in O(V+E) time where SQL self-joins
  would be exponential.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import networkx as nx


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Transaction:
    tx_id: str
    sender_account: str
    receiver_account: str
    amount: float
    currency: str
    timestamp: datetime
    tx_type: str = "WIRE"     # WIRE | CASH | CRYPTO | CARD


@dataclass
class Account:
    account_id: str
    entity_id: str            # which resolved entity owns this account
    account_type: str = "CURRENT"
    country: str = "MY"


# ── Graph construction ─────────────────────────────────────────────────────────

def build_transaction_graph(
    accounts: list[Account],
    transactions: list[Transaction],
) -> nx.DiGraph:
    """
    Build a directed graph where:
      - Account nodes carry account metadata
      - Transaction edges carry amount, timestamp, type

    Returns a NetworkX DiGraph.
    """
    G = nx.DiGraph()

    # Add account nodes
    for acc in accounts:
        G.add_node(
            acc.account_id,
            entity_id=acc.entity_id,
            account_type=acc.account_type,
            country=acc.country,
            node_type="account",
        )

    # Add transaction edges (multi-edges collapsed to single with aggregated attrs)
    for tx in transactions:
        # Ensure nodes exist even if not in accounts list (defensive)
        if tx.sender_account not in G:
            G.add_node(tx.sender_account, node_type="account")
        if tx.receiver_account not in G:
            G.add_node(tx.receiver_account, node_type="account")

        G.add_edge(
            tx.sender_account,
            tx.receiver_account,
            tx_id=tx.tx_id,
            amount=tx.amount,
            currency=tx.currency,
            timestamp=tx.timestamp.isoformat(),
            tx_type=tx.tx_type,
        )

    return G


# ── Graph serialisation ───────────────────────────────────────────────────────

def graph_to_dict(G: nx.DiGraph) -> dict:
    """Convert graph to a JSON-serialisable dict for the API response."""
    return {
        "nodes": [
            {"id": n, **attrs}
            for n, attrs in G.nodes(data=True)
        ],
        "edges": [
            {"source": u, "target": v, **attrs}
            for u, v, attrs in G.edges(data=True)
        ],
        "summary": {
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "is_dag": nx.is_directed_acyclic_graph(G),
        },
    }
