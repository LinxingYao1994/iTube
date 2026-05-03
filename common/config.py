"""Shared configuration. Reads env vars with sensible local defaults."""
from __future__ import annotations
import os
from dataclasses import dataclass


@dataclass
class Config:
    postgres_url: str = os.getenv(
        "POSTGRES_URL", "postgresql://vidrec:vidrec@localhost:5432/vidrec"
    )
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    kafka_bootstrap: str = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")

    # Service URLs
    retrieval_url: str = os.getenv("RETRIEVAL_URL", "http://localhost:8001")
    l1_url: str = os.getenv("L1_URL", "http://localhost:8002")
    l2_url: str = os.getenv("L2_URL", "http://localhost:8003")

    # Topics
    topic_impressions: str = "rec.impressions"
    topic_clicks: str = "rec.clicks"
    topic_watches: str = "rec.watches"

    # Model dims
    embedding_dim: int = 64
    tag_vector_dim: int = 32
    n_categorical_buckets: int = 100_000     # hash bucket size for sparse features

    # Pipeline shape
    retrieval_k: int = 1000
    l1_k: int = 200
    l2_k: int = 20

    # Paths
    data_dir: str = os.getenv("DATA_DIR", "./data")
    model_dir: str = os.getenv("MODEL_DIR", "./data/models")
    faiss_index_path: str = os.getenv("FAISS_INDEX_PATH", "./data/models/faiss.index")


CFG = Config()
