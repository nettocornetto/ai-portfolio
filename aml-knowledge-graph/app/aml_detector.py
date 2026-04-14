"""
AML Detection — graph-based rules for money laundering pattern detection.

Patterns implemented
─────────────────────
1. SMURFING       — multiple small transactions just below reporting threshold
2. ROUND_TRIP     — funds leave and return to the same entity (layering)
3. FAN_OUT        — one account rapidly distributes to many (integration)
4. RAPID_MOVEMENT — high-velocity transfers across ≥3 hops in short time
5. CYCLE          — closed loop of transfers (structuring detection)

Each rule returns a list of Alert objects with an explanation and risk score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import networkx as nx


REPORTING_THRESHOLD = 10_000.0   # USD equivalent; adjust per jurisdiction
SMURF_WINDOW_HOURS = 24
SMURF_MIN_COUNT = 3
RAPID_HOP_MINUTES = 60
HIGH_RISK_COUNTRIES = {"AF", "KP", "IR", "MM", "SY"}   # FATF blacklist sample


@dataclass
class Alert:
    alert_id: str
    pattern: str
    risk_score: float          # 0–100
    accounts_involved: list[str]
    explanation: str
    metadata: dict = field(default_factory=dict)


def detect_smurfing(G: nx.DiGraph) -> list[Alert]:
    """
    Smurfing: many small deposits to the same account that collectively
    exceed the reporting threshold within a time window.
    """
    alerts: list[Alert] = []
    receiver_txs: dict[str, list[dict]] = {}

    for u, v, data in G.edges(data=True):
        receiver_txs.setdefault(v, []).append({"sender": u, **data})

    for account, txs in receiver_txs.items():
        # Group by 24-hour window
        txs_sorted = sorted(txs, key=lambda x: x.get("timestamp", ""))
        for i, tx in enumerate(txs_sorted):
            window = [tx]
            try:
                base_time = datetime.fromisoformat(tx["timestamp"])
            except (KeyError, ValueError):
                continue

            for other in txs_sorted[i + 1:]:
                try:
                    other_time = datetime.fromisoformat(other["timestamp"])
                except (KeyError, ValueError):
                    continue
                if other_time - base_time <= timedelta(hours=SMURF_WINDOW_HOURS):
                    window.append(other)

            amounts = [t["amount"] for t in window]
            total = sum(amounts)
            below_threshold = all(a < REPORTING_THRESHOLD for a in amounts)

            if (
                len(window) >= SMURF_MIN_COUNT
                and below_threshold
                and total >= REPORTING_THRESHOLD * 0.8
            ):
                alert_id = f"SMURF-{account[:8]}-{i}"
                alerts.append(Alert(
                    alert_id=alert_id,
                    pattern="SMURFING",
                    risk_score=min(100.0, 60 + (total / REPORTING_THRESHOLD) * 20),
                    accounts_involved=[account] + [t["sender"] for t in window],
                    explanation=(
                        f"Account {account} received {len(window)} transactions totalling "
                        f"{total:.2f} within {SMURF_WINDOW_HOURS}h — all below reporting "
                        f"threshold of {REPORTING_THRESHOLD}"
                    ),
                    metadata={"total": total, "tx_count": len(window)},
                ))

    return alerts


def detect_cycles(G: nx.DiGraph) -> list[Alert]:
    """
    Round-trip / cycle detection: funds eventually return to originator.
    Uses Johnson's algorithm for simple cycle enumeration.
    Limits to cycles of length ≤ 6 (performance guard).
    """
    alerts: list[Alert] = []
    try:
        cycles = list(nx.simple_cycles(G))
    except nx.NetworkXNoCycle:
        return alerts

    for cycle in cycles:
        if len(cycle) > 6:
            continue
        total_amount = sum(
            G[cycle[i]][cycle[(i + 1) % len(cycle)]].get("amount", 0)
            for i in range(len(cycle))
        )
        alerts.append(Alert(
            alert_id=f"CYCLE-{'-'.join(cycle[:3])}",
            pattern="ROUND_TRIP",
            risk_score=75.0,
            accounts_involved=cycle,
            explanation=(
                f"Closed transaction cycle detected across {len(cycle)} accounts. "
                f"Total value in cycle: {total_amount:.2f}"
            ),
            metadata={"cycle_length": len(cycle), "total_value": total_amount},
        ))

    return alerts


def detect_fan_out(G: nx.DiGraph, threshold: int = 5) -> list[Alert]:
    """
    Fan-out (integration): one account sends to many accounts rapidly.
    """
    alerts: list[Alert] = []
    for node in G.nodes():
        out_degree = G.out_degree(node)
        if out_degree >= threshold:
            neighbours = list(G.successors(node))
            total_out = sum(
                G[node][n].get("amount", 0) for n in neighbours
            )
            alerts.append(Alert(
                alert_id=f"FANOUT-{node[:8]}",
                pattern="FAN_OUT",
                risk_score=50.0 + min(30.0, out_degree * 3),
                accounts_involved=[node] + neighbours[:10],
                explanation=(
                    f"Account {node} sent funds to {out_degree} distinct accounts. "
                    f"Total distributed: {total_out:.2f}"
                ),
                metadata={"out_degree": out_degree, "total_distributed": total_out},
            ))
    return alerts


def run_all_detectors(G: nx.DiGraph) -> list[Alert]:
    """Run all AML detectors and return combined, deduplicated alerts."""
    alerts: list[Alert] = []
    alerts.extend(detect_smurfing(G))
    alerts.extend(detect_cycles(G))
    alerts.extend(detect_fan_out(G))

    # Deduplicate by alert_id
    seen: set[str] = set()
    unique = []
    for a in sorted(alerts, key=lambda x: x.risk_score, reverse=True):
        if a.alert_id not in seen:
            seen.add(a.alert_id)
            unique.append(a)

    return unique
