FROM python:3.11-slim

WORKDIR /app

# Java is required for PySpark
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jdk curl \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY jobs/ ./jobs/
RUN mkdir -p /app/data/input /app/data/output /app/data/checkpoints

# Default: run the full pipeline
CMD ["python", "jobs/pipeline.py"]
