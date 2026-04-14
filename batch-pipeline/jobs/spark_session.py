"""
Spark session factory.

Why Delta Lake?
  Delta adds ACID transactions, schema enforcement, and time-travel
  (query previous versions) on top of Parquet files.  Databricks runs
  Delta natively — this local setup is 100% compatible with Databricks jobs.
  Point INPUT_PATH / OUTPUT_PATH at an s3:// URI to run on AWS.

Databricks vs local
  On Databricks: replace spark_session.py with spark = SparkSession.builder.getOrCreate()
  (Databricks provides the session automatically).
  Everything else in this codebase is identical.
"""

import os

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def get_spark(app_name: str = "BatchPipeline") -> SparkSession:
    """Build and return a Delta-enabled SparkSession."""
    builder = (
        SparkSession.builder.appName(app_name)
        # Delta Lake extensions
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Optimise for local/single-node execution
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        # Logging — reduce Spark verbosity in local mode
        .config("spark.logConf", "false")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
