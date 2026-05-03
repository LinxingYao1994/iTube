FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY services/retrieval/requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy shared code + this service
COPY common /app/common
COPY services/__init__.py /app/services/__init__.py
COPY services/training /app/services/training
COPY services/retrieval /app/services/retrieval

ENV PYTHONPATH=/app
EXPOSE 8001
CMD ["uvicorn", "services.retrieval.main:app", "--host", "0.0.0.0", "--port", "8001"]
