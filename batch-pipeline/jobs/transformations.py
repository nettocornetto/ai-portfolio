"""
Transformations — pure PySpark DataFrame functions.

Design rules
────────────
1. Every function takes a DataFrame in, returns a DataFrame out.
   No side effects, no Spark session references.  Easy to unit test.
2. Each function documents WHY the transform exists, not just what it does.
3. All column names are constants at the top — refactor-proof.

This mirrors how Databricks notebook cells are structured in production,
but extracted into a proper Python module for testability and reuse.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, TimestampType
from pyspark.sql.window import Window

# ── Column name constants ──────────────────────────────────────────────────────
TX_ID          = "transaction_id"
SENDER         = "sender_account"
RECEIVER       = "receiver_account"
AMOUNT         = "amount"
CURRENCY       = "currency"
TX_TIMESTAMP   = "transaction_timestamp"
TX_TYPE        = "transaction_type"
ENTITY_ID      = "entity_id"
RISK_SCORE     = "risk_score"
PROCESSED_AT   = "processed_at"
PARTITION_DATE = "partition_date"


# ── Schema enforcement ─────────────────────────────────────────────────────────

EXPECTED_COLUMNS = {TX_ID, SENDER, RECEIVER, AMOUNT, CURRENCY, TX_TIMESTAMP, TX_TYPE}


def enforce_schema(df: DataFrame) -> DataFrame:
    """
    Cast columns to canonical types and raise if required columns are missing.
    Prevents downstream failures from unexpected schema drift.
    """
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")

    return (
        df
        .withColumn(TX_ID,        F.col(TX_ID).cast(StringType()))
        .withColumn(SENDER,       F.col(SENDER).cast(StringType()))
        .withColumn(RECEIVER,     F.col(RECEIVER).cast(StringType()))
        .withColumn(AMOUNT,       F.col(AMOUNT).cast(DoubleType()))
        .withColumn(CURRENCY,     F.col(CURRENCY).cast(StringType()))
        .withColumn(TX_TIMESTAMP, F.to_timestamp(F.col(TX_TIMESTAMP)))
        .withColumn(TX_TYPE,      F.col(TX_TYPE).cast(StringType()))
    )


# ── Data quality ───────────────────────────────────────────────────────────────

def drop_duplicates(df: DataFrame) -> DataFrame:
    """Remove duplicate transactions by TX_ID (idempotent re-runs safe)."""
    before = df.count()
    deduped = df.dropDuplicates([TX_ID])
    after = deduped.count()
    if before != after:
        print(f"[DQ] Dropped {before - after} duplicate rows.")
    return deduped


def filter_invalid_amounts(df: DataFrame) -> DataFrame:
    """
    Reject transactions with zero or negative amounts.
    In production: route these to a quarantine Delta table for review.
    """
    valid = df.filter(F.col(AMOUNT) > 0)
    invalid_count = df.count() - valid.count()
    if invalid_count > 0:
        print(f"[DQ] Quarantined {invalid_count} records with invalid amounts.")
    return valid


def standardise_currency(df: DataFrame) -> DataFrame:
    """
    Normalise currency codes to uppercase (data sources are inconsistent).
    MYR, myr, Myr → MYR
    """
    return df.withColumn(CURRENCY, F.upper(F.trim(F.col(CURRENCY))))


# ── Feature engineering ────────────────────────────────────────────────────────

def add_rolling_features(df: DataFrame) -> DataFrame:
    """
    For each sender account, compute a 7-day rolling window of:
      - tx_count_7d    : number of transactions in the last 7 days
      - tx_volume_7d   : total amount sent in the last 7 days
      - avg_tx_7d      : average transaction size

    These features feed downstream ML risk models.
    Window functions are computed in Spark — no collect() to driver.
    """
    # Convert timestamp to unix seconds for range-based windows
    df = df.withColumn("_ts_epoch", F.unix_timestamp(F.col(TX_TIMESTAMP)))

    seven_days_secs = 7 * 24 * 3600
    w = (
        Window
        .partitionBy(SENDER)
        .orderBy("_ts_epoch")
        .rangeBetween(-seven_days_secs, 0)
    )

    return (
        df
        .withColumn("tx_count_7d",  F.count(TX_ID).over(w).cast(LongType()))
        .withColumn("tx_volume_7d", F.sum(AMOUNT).over(w))
        .withColumn("avg_tx_7d",    F.avg(AMOUNT).over(w))
        .drop("_ts_epoch")
    )


def add_risk_flag(df: DataFrame, threshold_amount: float = 9000.0) -> DataFrame:
    """
    Simple rule-based risk score.
    In production: call your ML model endpoint or use MLflow for scoring.

    Rules:
      - Amount near reporting threshold (structuring indicator) → +40 pts
      - Transaction type is CASH → +20 pts
      - High velocity (tx_count_7d > 10) → +25 pts
      - High volume (tx_volume_7d > 50000) → +15 pts
    """
    score = (
        F.when(F.col(AMOUNT) >= threshold_amount, 40).otherwise(0)
        + F.when(F.col(TX_TYPE) == "CASH", 20).otherwise(0)
        + F.when(F.col("tx_count_7d") > 10, 25).otherwise(0)
        + F.when(F.col("tx_volume_7d") > 50_000, 15).otherwise(0)
    )

    return df.withColumn(RISK_SCORE, score.cast(DoubleType()))


# ── Audit metadata ─────────────────────────────────────────────────────────────

def add_audit_columns(df: DataFrame) -> DataFrame:
    """
    Append pipeline metadata columns for lineage tracking.
    These columns let you answer: "which pipeline run produced this row?"
    """
    return (
        df
        .withColumn(PROCESSED_AT,   F.current_timestamp())
        .withColumn(PARTITION_DATE, F.to_date(F.col(TX_TIMESTAMP)))
    )


# ── Aggregations ───────────────────────────────────────────────────────────────

def daily_summary(df: DataFrame) -> DataFrame:
    """
    Roll up to a daily-per-account summary table.
    Useful for dashboards, regulatory reporting, and anomaly baselines.
    """
    return (
        df
        .groupBy(PARTITION_DATE, SENDER)
        .agg(
            F.count(TX_ID).alias("daily_tx_count"),
            F.sum(AMOUNT).alias("daily_volume"),
            F.avg(AMOUNT).alias("daily_avg_amount"),
            F.max(RISK_SCORE).alias("max_risk_score"),
            F.countDistinct(RECEIVER).alias("distinct_receivers"),
        )
        .orderBy(PARTITION_DATE, F.col("daily_volume").desc())
    )
