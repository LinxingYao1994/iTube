FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY services/retrieval/requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY common /app/common
COPY services/__init__.py /app/services/__init__.py
COPY services/serving /app/services/serving
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "services.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
