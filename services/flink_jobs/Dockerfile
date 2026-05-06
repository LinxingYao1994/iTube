FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY services/retrieval/requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY common /app/common
COPY services/__init__.py /app/services/__init__.py
COPY services/flink_jobs /app/services/flink_jobs
ENV PYTHONPATH=/app
CMD ["python", "services/flink_jobs/feature_aggregator_py.py"]
