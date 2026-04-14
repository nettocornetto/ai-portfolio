"""
Tests for the batch pipeline — uses a local SparkSession.
Run with: pytest tests/ -v
"""

import pytest

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    PYSPARK_AVAILABLE = True
except ImportError:
    PYSPARK_AVAILABLE = False

pytestmark = pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not installed")


@pytest.fixture(scope="session")
def spark():
    spark = (
        SparkSession.builder
        .appName("TestPipeline")
        .master("local[1]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    yield spark
    spark.stop()


@pytest.fixture
def sample_df(spark):
    import sys
    sys.path.insert(0, "jobs")
    data = [
        ("TX000001", "ACC_A", "ACC_B", 5000.0, "MYR", "2024-01-01T10:00:00", "WIRE"),
        ("TX000002", "ACC_A", "ACC_C", 9800.0, "myr", "2024-01-01T11:00:00", "CASH"),
        ("TX000003", "ACC_D", "ACC_E", 200.0,  "USD", "2024-01-02T09:00:00", "WIRE"),
        ("TX000001", "ACC_A", "ACC_B", 5000.0, "MYR", "2024-01-01T10:00:00", "WIRE"),  # duplicate
        ("TX000005", "ACC_F", "ACC_G", -50.0,  "SGD", "2024-01-03T08:00:00", "WIRE"),  # invalid
    ]
    columns = [
        "transaction_id", "sender_account", "receiver_account",
        "amount", "currency", "transaction_timestamp", "transaction_type",
    ]
    return spark.createDataFrame(data, schema=columns)


def test_drop_duplicates(spark, sample_df):
    import sys; sys.path.insert(0, "jobs")
    from transformations import drop_duplicates
    result = drop_duplicates(sample_df)
    assert result.count() == 4   # one duplicate removed


def test_filter_invalid_amounts(spark, sample_df):
    import sys; sys.path.insert(0, "jobs")
    from transformations import filter_invalid_amounts
    result = filter_invalid_amounts(sample_df)
    assert result.filter(F.col("amount") <= 0).count() == 0


def test_standardise_currency(spark, sample_df):
    import sys; sys.path.insert(0, "jobs")
    from transformations import standardise_currency
    result = standardise_currency(sample_df)
    currencies = [r.currency for r in result.select("currency").collect()]
    assert all(c == c.upper() for c in currencies), "All currencies should be uppercase"


def test_add_risk_flag(spark, sample_df):
    import sys; sys.path.insert(0, "jobs")
    from transformations import (
        add_risk_flag,
        add_rolling_features,
        drop_duplicates,
        enforce_schema,
        filter_invalid_amounts,
        standardise_currency,
    )
    df = (
        sample_df
        .transform(enforce_schema)
        .transform(drop_duplicates)
        .transform(filter_invalid_amounts)
        .transform(standardise_currency)
        .transform(add_rolling_features)
        .transform(add_risk_flag)
    )
    assert "risk_score" in df.columns
    # CASH transaction near threshold should score high
    cash_scores = [
        r.risk_score for r in df.filter(F.col("transaction_type") == "CASH").select("risk_score").collect()
    ]
    assert any(s >= 60 for s in cash_scores), "High-risk CASH transactions should score ≥ 60"


def test_dq_report_catches_empty(spark):
    import sys; sys.path.insert(0, "jobs")
    from data_quality import run_dq_checks, DQStatus
    empty_df = spark.createDataFrame([], schema="transaction_id STRING, amount DOUBLE")
    report = run_dq_checks(empty_df, min_row_count=1)
    assert not report.passed
    row_check = next(c for c in report.checks if c.name == "row_count")
    assert row_check.status == DQStatus.FAIL
