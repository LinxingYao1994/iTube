"""Lightweight feature aggregator — Python alternative to the Flink job.

Consumes Kafka topics and writes two kinds of real-time features to Redis:

  1. ctr_5min / impressions_5min  — sliding 5-minute CTR per user.
     Read by the serving layer and forwarded to L1/L2 as a dense feature.

  2. tag_affinity  — exponential moving average of the 32-d tag_vector of
     every video the user watches (completion_pct > 0.1).
     Read by the retrieval service to shift the FAISS query toward the user's
     current session interest without retraining.

Redis key TTLs:
  ctr_5min / impressions_5min : 600 s  (10 min — stale if no activity)
  tag_affinity                : 86400 s (24 h — persists across sessions)
  session_clicks is written by the event collector, not here.
"""
from __future__ import annotations
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from kafka import KafkaConsumer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import get_redis, pg_cursor  # noqa
from common.config import CFG  # noqa

WINDOW_SEC = 300   # 5-min rolling CTR window
TAG_ALPHA  = 0.3   # EMA weight for new watch event (higher = more reactive)


def load_video_tags() -> dict[str, np.ndarray]:
    """Cache all video tag_vectors in memory at startup (5K × 32-d ≈ 640 KB)."""
    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT video_id, tag_vector FROM videos WHERE tag_vector IS NOT NULL")
        return {r["video_id"]: np.array(r["tag_vector"], dtype=np.float32) for r in cur.fetchall()}


def update_tag_affinity(redis, uid: str, tag_vec: np.ndarray) -> None:
    """EMA update of the user's running tag-affinity vector in Redis."""
    key = f"user:{uid}:tag_affinity"
    raw = redis.get(key)
    if raw:
        aff = np.array(json.loads(raw), dtype=np.float32)
        aff = (1 - TAG_ALPHA) * aff + TAG_ALPHA * tag_vec
    else:
        aff = tag_vec.copy()
    norm = np.linalg.norm(aff)
    if norm > 0:
        aff /= norm
    redis.set(key, json.dumps(aff.tolist()), ex=86400)


def main():
    print("Loading video tag vectors from Postgres…")
    video_tags = load_video_tags()
    print(f"  {len(video_tags)} videos cached")

    consumer = KafkaConsumer(
        CFG.topic_impressions,
        CFG.topic_clicks,
        CFG.topic_watches,
        bootstrap_servers=CFG.kafka_bootstrap,
        group_id="feature-aggregator-py",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="latest",
    )
    redis = get_redis()
    print("Feature aggregator started — consuming Kafka")

    user_impr:   dict[str, deque] = {}
    user_clicks: dict[str, deque] = {}
    last_flush = time.time()

    for msg in consumer:
        topic   = msg.topic
        payload = msg.value
        uid     = payload.get("user_id")
        if not uid:
            continue
        now = time.time()

        if topic == CFG.topic_impressions:
            user_impr.setdefault(uid, deque()).append(now)

        elif topic == CFG.topic_clicks:
            user_clicks.setdefault(uid, deque()).append(now)

        elif topic == CFG.topic_watches:
            vid = payload.get("video_id", "")
            # Tag affinity: update on meaningful watches only
            if payload.get("completion_pct", 0) > 0.1 and vid in video_tags:
                update_tag_affinity(redis, uid, video_tags[vid])

        # Flush CTR to Redis every 5 s
        if now - last_flush > 5:
            cutoff = now - WINDOW_SEC
            for u, q in user_impr.items():
                while q and q[0] < cutoff:
                    q.popleft()
                imp = len(q)
                clk_q = user_clicks.get(u, deque())
                while clk_q and clk_q[0] < cutoff:
                    clk_q.popleft()
                clk = len(clk_q)
                if imp > 0:
                    redis.set(f"user:{u}:ctr_5min",         f"{clk/imp:.4f}", ex=600)
                    redis.set(f"user:{u}:impressions_5min",  imp,              ex=600)
            last_flush = now


if __name__ == "__main__":
    main()
