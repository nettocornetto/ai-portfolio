"""
Batch Data Pipeline — main orchestrator.

This is the entry point for the Spark job.  On Databricks, this file
is submitted via `dbutils.notebook.run()` or Databricks Jobs.

Pipeline stages
───────────────
1. INGEST      — read raw JSON/CSV transaction data
2. DQ CHECK    — validate data quality; fail fast if critical issues
3. TRANSFORM   — schema enforcement, dedup, cleaning, feature engineering
4. RISK SCORE  — rule-based risk flagging (swap for ML model in production)
5. WRITE       — persist enriched data to Delta tables (partitioned by date)
6. SUMMARISE   — write daily aggregation table
7. REPORT      — print DQ and pipeline run summary

Usage
─────
Local:      python jobs/pipeline.py
Databricks: databricks runs submit --existing-cluster-id <id> --python-file pipeline.py
Docker:     docker compose --profile pipeline up batch-pipeline
"""

import json
import os
import sys
from datetime import datetime

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from data_quality import run_dq_checks
from spark_session import get_spark
from transformations import (
    add_audit_columns,
    add_risk_flag,
    add_rolling_features,
    daily_summary,
    drop_duplicates,
    enforce_schema,
    filter_invalid_amounts,
    standardise_currency,
)

INPUT_PATH  = os.getenv("PIPELINE_INPUT_PATH",  "./data/input")
OUTPUT_PATH = os.getenv("PIPELINE_OUTPUT_PATH", "./data/output")
RUN_ID      = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")


# ── Input schema (explicit = faster + safer than inferSchema=true) ─────────────

RAW_SCHEMA = StructType([
    StructField("transaction_id",        StringType(),    nullable=False),
    StructField("sender_account",        StringType(),    nullable=False),
    StructField("receiver_account",      StringType(),    nullable=False),
    StructField("amount",                DoubleType(),    nullable=False),
    StructField("currency",              StringType(),    nullable=True),
    StructField("transaction_timestamp", StringType(),    nullable=False),
    StructField("transaction_type",      StringType(),    nullable=True),
])


def ingest(spark, path: str) -> DataFrame:
    """Read raw data.  Supports JSON (default), CSV, Parquet — change format below."""
    print(f"[INGEST] Reading from {path}")
    try:
        df = spark.read.schema(RAW_SCHEMA).json(path)
    except Exception:
        # Fallback: create a small synthetic dataset so the pipeline can run
        # without real data — great for local demos and CI
        print("[INGEST] No input files found — generating synthetic demo data.")
        df = _generate_demo_data(spark)
    return df


def _generate_demo_data(spark) -> DataFrame:
    """Generate 500 synthetic transactions for local demo/testing."""
    import random
    from datetime import timedelta

    random.seed(42)
    base = datetime(2024, 1, 1)
    accounts = [f"ACC_{i:04d}" for i in range(50)]
    types = ["WIRE", "CASH", "WIRE", "WIRE", "CARD"]  # weighted towards WIRE

    rows = []
    for i in range(500):
        ts = base + timedelta(hours=random.randint(0, 720))
        rows.append({
            "transaction_id":        f"TX{i:06d}",
            "sender_account":        random.choice(accounts),
            "receiver_account":      random.choice(accounts),
            "amount":                round(random.uniform(100, 15000), 2),
            "currency":              random.choice(["MYR", "USD", "SGD", "myr"]),
            "transaction_timestamp": ts.isoformat(),
            "transaction_type":      random.choice(types),
        })

    return spark.createDataFrame(rows, schema=RAW_SCHEMA)


def write_delta(df: DataFrame, path: str, partition_col: str = "partition_date") -> None:
    """Write a DataFrame to a Delta table, partitioned by date."""
    print(f"[WRITE] Writing Delta table to {path}")
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .partitionBy(partition_col)
        .save(path)
    )
    print(f"[WRITE] Done. Rows written: {df.count()}")


def main():
    print(f"\n{'='*60}")
    print(f"Batch Pipeline RUN_ID={RUN_ID}")
    print(f"{'='*60}\n")

    spark = get_spark("BatchPipeline")

    # ── Stage 1: Ingest ─────────────────────────────────────────────────
    raw_df = ingest(spark, INPUT_PATH)
    raw_df.printSchema()
    print(f"[INGEST] Raw row count: {raw_df.count()}")

    # ── Stage 2: Data Quality ────────────────────────────────────────────
    dq_report = run_dq_checks(raw_df, min_row_count=1)
    dq_report.print_report()

    if not dq_report.passed:
        print("[PIPELINE] ❌ DQ checks failed — aborting pipeline.")
        sys.exit(1)

    # ── Stage 3: Transform ───────────────────────────────────────────────
    print("[TRANSFORM] Applying transformations...")
    df = (
        raw_df
        .transform(enforce_schema)
        .transform(drop_duplicates)
        .transform(filter_invalid_amounts)
        .transform(standardise_currency)
    )

    # ── Stage 4: Feature Engineering + Risk Scoring ──────────────────────
    print("[FEATURES] Computing rolling features and risk scores...")
    df = df.transform(add_rolling_features).transform(add_risk_flag)

    # ── Stage 5: Audit columns ───────────────────────────────────────────
    df = df.transform(add_audit_columns)
    df.printSchema()

    # ── Stage 6: Write enriched table ────────────────────────────────────
    write_delta(df, f"{OUTPUT_PATH}/transactions_enriched")

    # ── Stage 7: Write daily summary table ───────────────────────────────
    summary_df = daily_summary(df)
    summary_df.show(20, truncate=False)
    write_delta(summary_df, f"{OUTPUT_PATH}/daily_summary", partition_col="partition_date")

    # ── Done ──────────────────────────────────────────────────────────────
    high_risk = df.filter(F.col("risk_score") >= 60).count()
    print(f"\n{'='*60}")
    print(f"Pipeline complete — RUN_ID={RUN_ID}")
    print(f"  Total transactions processed : {df.count()}")
    print(f"  High-risk transactions (≥60) : {high_risk}")
    print(f"  Output location              : {OUTPUT_PATH}")
    print(f"{'='*60}\n")

    spark.stop()


if __name__ == "__main__":
    main()
