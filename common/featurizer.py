"""Hashing trick featurizer.

Sparse categorical features (channel_id, video_id, tag, country, etc.) are
hashed into a fixed bucket space. This is the standard production approach
for unbounded vocabularies — no need for per-feature vocab files, and it
generalizes to unseen values at serving time.
"""
from __future__ import annotations
import hashlib
from .config import CFG


def hash_bucket(value: str, n_buckets: int = CFG.n_categorical_buckets) -> int:
    """Stable hash to [0, n_buckets). md5 is fine here — speed-bound, not crypto."""
    if value is None:
        value = "<NULL>"
    h = hashlib.md5(str(value).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % n_buckets


def featurize_sparse(features: dict[str, str], n_buckets: int = CFG.n_categorical_buckets) -> list[int]:
    """Return a list of bucket indices, one per feature, in deterministic order.

    We prefix each value with the feature name to avoid collisions across
    features that happen to share string values (e.g. "US" as both country
    and language code).
    """
    keys = sorted(features.keys())
    return [hash_bucket(f"{k}={features[k]}", n_buckets) for k in keys]
