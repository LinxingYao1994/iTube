"""Deterministic A/B experiment bucketing.

Each experiment has weighted arms. A user_id deterministically maps to one
arm via stable hashing. This is the standard pattern — no per-request
decisions, no flapping users between arms, easy offline analysis since the
arm is logged with every event.
"""
from __future__ import annotations
import hashlib


def assign_arm(user_id: str, experiment_id: str, arms: dict[str, int]) -> str:
    """
    arms: {"control": 500, "treatment": 500}  # weights, must sum > 0
    Returns: arm name.
    """
    total = sum(arms.values())
    if total <= 0:
        return next(iter(arms.keys()))

    h = hashlib.md5(f"{experiment_id}:{user_id}".encode()).digest()
    bucket = int.from_bytes(h[:4], "big") % total
    cum = 0
    for arm, w in arms.items():
        cum += w
        if bucket < cum:
            return arm
    return arm  # fallback
