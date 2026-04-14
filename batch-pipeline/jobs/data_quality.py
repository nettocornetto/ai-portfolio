"""
Data Quality Reporter.

Runs a suite of DQ checks and produces a structured report.
In production, fail the pipeline (raise) on critical failures,
or write the report to a monitoring table and send a Slack alert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class DQStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class DQCheck:
    name: str
    status: DQStatus
    actual: float | int | str
    threshold: float | int | str | None = None
    detail: str = ""


@dataclass
class DQReport:
    checks: list[DQCheck] = field(default_factory=list)

    def add(self, check: DQCheck) -> None:
        self.checks.append(check)

    @property
    def passed(self) -> bool:
        return all(c.status != DQStatus.FAIL for c in self.checks)

    def summary(self) -> dict:
        return {
            "overall": "PASS" if self.passed else "FAIL",
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "actual": c.actual,
                    "threshold": c.threshold,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }

    def print_report(self) -> None:
        print("\n" + "=" * 60)
        print("DATA QUALITY REPORT")
        print("=" * 60)
        for c in self.checks:
            icon = "✅" if c.status == DQStatus.PASS else ("⚠️ " if c.status == DQStatus.WARN else "❌")
            print(f"{icon}  {c.name}: {c.actual}  (threshold: {c.threshold})  {c.detail}")
        print("=" * 60)
        print(f"Overall: {'PASS ✅' if self.passed else 'FAIL ❌'}\n")


def run_dq_checks(df: DataFrame, min_row_count: int = 1) -> DQReport:
    """
    Run all DQ checks on the input DataFrame and return a report.

    Checks
    ──────
    1. Row count         — pipeline should not receive an empty dataset
    2. Null rate         — critical columns should not exceed 5% nulls
    3. Amount range      — no negative amounts
    4. Duplicate rate    — TX_IDs should be unique
    5. Currency values   — only known currency codes
    """
    report = DQReport()
    total = df.count()

    # ── 1. Row count ──────────────────────────────────────────────────────
    report.add(DQCheck(
        name="row_count",
        status=DQStatus.PASS if total >= min_row_count else DQStatus.FAIL,
        actual=total,
        threshold=min_row_count,
        detail="" if total >= min_row_count else "Dataset is empty or below minimum.",
    ))

    if total == 0:
        return report   # No point running further checks on empty data

    # ── 2. Null rate on critical columns ─────────────────────────────────
    NULL_THRESHOLD = 0.05
    for col in ("transaction_id", "sender_account", "amount"):
        if col not in df.columns:
            continue
        null_count = df.filter(F.col(col).isNull()).count()
        null_rate = null_count / total
        report.add(DQCheck(
            name=f"null_rate_{col}",
            status=DQStatus.PASS if null_rate <= NULL_THRESHOLD else DQStatus.FAIL,
            actual=round(null_rate, 4),
            threshold=NULL_THRESHOLD,
            detail=f"{null_count} nulls out of {total} rows.",
        ))

    # ── 3. Negative amounts ───────────────────────────────────────────────
    if "amount" in df.columns:
        neg_count = df.filter(F.col("amount") <= 0).count()
        report.add(DQCheck(
            name="negative_amount_count",
            status=DQStatus.PASS if neg_count == 0 else DQStatus.WARN,
            actual=neg_count,
            threshold=0,
            detail="Non-positive amounts will be quarantined.",
        ))

    # ── 4. Duplicate rate ─────────────────────────────────────────────────
    if "transaction_id" in df.columns:
        distinct = df.select("transaction_id").distinct().count()
        dup_count = total - distinct
        dup_rate = dup_count / total
        report.add(DQCheck(
            name="duplicate_rate",
            status=DQStatus.PASS if dup_rate < 0.01 else DQStatus.WARN,
            actual=round(dup_rate, 4),
            threshold=0.01,
            detail=f"{dup_count} duplicate transaction IDs.",
        ))

    # ── 5. Currency validity ──────────────────────────────────────────────
    KNOWN_CURRENCIES = {"MYR", "USD", "SGD", "EUR", "GBP", "JPY", "CNY", "AUD"}
    if "currency" in df.columns:
        invalid = (
            df
            .withColumn("_upper_currency", F.upper(F.col("currency")))
            .filter(~F.col("_upper_currency").isin(list(KNOWN_CURRENCIES)))
            .count()
        )
        report.add(DQCheck(
            name="invalid_currency_count",
            status=DQStatus.PASS if invalid == 0 else DQStatus.WARN,
            actual=invalid,
            threshold=0,
            detail=f"Expected currencies: {KNOWN_CURRENCIES}",
        ))

    return report
