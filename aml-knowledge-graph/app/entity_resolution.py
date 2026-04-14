"""
Entity Resolution — deduplicating financial actors across messy records.

In Quantexa, entity resolution is the foundational step: the same real-world
person or company may appear across multiple data sources with slightly different
names, addresses, or identifiers.  This module implements the same concepts
using open-source tooling.

Pipeline
────────
1. Blocking   — group records that *could* match (cheap, fast)
2. Comparison — compute similarity scores between candidate pairs
3. Scoring    — threshold-based decision: same entity or not?
4. Clustering — transitively merge matched records into canonical entities
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class RawRecord:
    record_id: str
    name: str
    account_number: str
    address: str | None = None
    date_of_birth: str | None = None   # YYYY-MM-DD


@dataclass
class ResolvedEntity:
    entity_id: str
    canonical_name: str
    record_ids: list[str] = field(default_factory=list)
    confidence: float = 1.0


# ── Normalisation helpers ─────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, remove accents, collapse whitespace, strip punctuation."""
    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _blocking_key(record: RawRecord) -> str:
    """Create a coarse key for blocking — only records with the same key are compared.

    Strategy: first 3 chars of normalised name + first 4 chars of account number.
    In production you would use multiple blocking passes (multi-pass blocking).
    """
    name_key = _normalise(record.name)[:3]
    acc_key = re.sub(r"\D", "", record.account_number)[:4]
    return f"{name_key}_{acc_key}"


# ── Similarity functions ──────────────────────────────────────────────────────

def _jaro_winkler(s1: str, s2: str) -> float:
    """Simplified Jaro-Winkler similarity (0-1).  Use `jellyfish` in prod."""
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0

    match_dist = max(len(s1), len(s2)) // 2 - 1
    s1_matches = [False] * len(s1)
    s2_matches = [False] * len(s2)

    matches = 0
    transpositions = 0

    for i, c1 in enumerate(s1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len(s2))
        for j in range(start, end):
            if not s2_matches[j] and c1 == s2[j]:
                s1_matches[i] = s2_matches[j] = True
                matches += 1
                break

    if not matches:
        return 0.0

    k = 0
    for i, matched in enumerate(s1_matches):
        if matched:
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                transpositions += 1
            k += 1

    jaro = (matches / len(s1) + matches / len(s2) + (matches - transpositions / 2) / matches) / 3

    prefix = 0
    for s1c, s2c in zip(s1, s2):
        if s1c == s2c and prefix < 4:
            prefix += 1
        else:
            break

    return jaro + prefix * 0.1 * (1 - jaro)


def _compare_records(a: RawRecord, b: RawRecord) -> float:
    """Return a composite similarity score in [0, 1] between two records."""
    name_sim = _jaro_winkler(_normalise(a.name), _normalise(b.name))
    acc_sim = 1.0 if a.account_number == b.account_number else 0.0

    dob_sim = 0.0
    if a.date_of_birth and b.date_of_birth:
        dob_sim = 1.0 if a.date_of_birth == b.date_of_birth else 0.0

    # Weighted combination
    return 0.5 * name_sim + 0.35 * acc_sim + 0.15 * dob_sim


# ── Main resolver ─────────────────────────────────────────────────────────────

MATCH_THRESHOLD = 0.80


def resolve_entities(records: list[RawRecord]) -> list[ResolvedEntity]:
    """
    Run the full entity resolution pipeline.

    Returns a list of ResolvedEntity objects where each groups one or more
    raw records that refer to the same real-world individual.
    """
    # 1. Blocking
    blocks: dict[str, list[RawRecord]] = {}
    for r in records:
        key = _blocking_key(r)
        blocks.setdefault(key, []).append(r)

    # 2 & 3. Compare within blocks, collect matches
    union_find: dict[str, str] = {r.record_id: r.record_id for r in records}

    def _find(x: str) -> str:
        while union_find[x] != x:
            union_find[x] = union_find[union_find[x]]
            x = union_find[x]
        return x

    def _union(x: str, y: str) -> None:
        union_find[_find(x)] = _find(y)

    for block_records in blocks.values():
        for i in range(len(block_records)):
            for j in range(i + 1, len(block_records)):
                score = _compare_records(block_records[i], block_records[j])
                if score >= MATCH_THRESHOLD:
                    _union(block_records[i].record_id, block_records[j].record_id)

    # 4. Build resolved entities
    clusters: dict[str, list[RawRecord]] = {}
    record_map = {r.record_id: r for r in records}
    for r in records:
        root = _find(r.record_id)
        clusters.setdefault(root, []).append(r)

    entities = []
    for root, cluster_records in clusters.items():
        entity_id = hashlib.sha1(root.encode()).hexdigest()[:12]
        # Pick the longest name as canonical (heuristic)
        canonical = max(cluster_records, key=lambda r: len(r.name)).name
        entities.append(
            ResolvedEntity(
                entity_id=entity_id,
                canonical_name=canonical,
                record_ids=[r.record_id for r in cluster_records],
                confidence=1.0 if len(cluster_records) == 1 else 0.85,
            )
        )

    return entities
