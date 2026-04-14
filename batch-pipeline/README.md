# Batch Data Pipeline

> **Resume claim:** _Architected automated batch data pipelines using Databricks and PySpark, and led technical design workshops to guide clients through architectural trade-offs_

---

## What it does

A production-grade PySpark pipeline that ingests raw financial transaction data,
validates it, engineers risk features, and writes enriched Delta Lake tables.

## Pipeline Stages

```
[1] INGEST     ─→ Read JSON/CSV from INPUT_PATH (or generate demo data)
[2] DQ CHECK   ─→ Null rates, duplicates, negative amounts, currency validity
[3] TRANSFORM  ─→ Schema cast, dedup, cleaning, currency normalisation
[4] FEATURES   ─→ 7-day rolling window: tx_count, volume, avg_amount
[5] RISK SCORE ─→ Rule-based scoring 0–100 (CASH, near-threshold, velocity)
[6] WRITE      ─→ Delta Lake — partitioned by date, ACID-safe overwrite
[7] SUMMARY    ─→ Daily aggregation table for dashboards
```

## Running locally (no Docker, no Databricks)

```bash
cd batch-pipeline
pip install -r requirements.txt
python jobs/pipeline.py
```

Output Delta tables appear at `./data/output/`.

## Drop your own data in

Create a JSON file at `batch-pipeline/data/input/transactions.json`:

```json
{"transaction_id": "TX001", "sender_account": "ACC_A", "receiver_account": "ACC_B",
 "amount": 9500.00, "currency": "MYR", "transaction_timestamp": "2024-06-01T10:30:00",
 "transaction_type": "CASH"}
```

Then re-run the pipeline — it will pick up your file automatically.

## Databricks compatibility

This pipeline is **identical** to what you'd run on Databricks.
To deploy to Databricks:

1. Upload this folder to DBFS or a Git repo connected to Databricks
2. Change `spark_session.py` — replace the builder with `spark = SparkSession.builder.getOrCreate()`
3. Point `INPUT_PATH` / `OUTPUT_PATH` at `s3://` or `abfss://` URIs
4. Submit via **Databricks Jobs UI** or CLI:
   ```bash
   databricks runs submit --existing-cluster-id <id> --python-file jobs/pipeline.py
   ```

## What to learn here

| Concept | Where to look |
|---------|--------------|
| Window functions (rolling 7d) | `transformations.py → add_rolling_features()` |
| Delta Lake write modes | `pipeline.py → write_delta()` |
| DataFrame chaining with `.transform()` | `pipeline.py → Stage 3` |
| DQ check architecture | `data_quality.py → DQReport` |
| Explicit schema vs inferSchema | `pipeline.py → RAW_SCHEMA` |

## Production upgrades

- Replace rule-based risk score with **MLflow-registered ML model** (`mlflow.pyfunc.spark_udf`)
- Add **Delta table constraints** (`ALTER TABLE ... ADD CONSTRAINT amount_positive CHECK (amount > 0)`)
- Wire the DQ report to **PagerDuty / Slack** on FAIL
- Add **schema evolution** handling (`mergeSchema=true`) for new source fields
- Use **Databricks Auto Loader** (`cloudFiles`) for real-time incremental ingestion from S3
