"""Lightweight feature aggregator — Python alternative to the Flink job.

Same job (consume Kafka topics, compute 5-min rolling CTR, write to Redis)
but as a single-process Python service. Use this if Flink is too heavy on
your PC, or for development. The Flink version is the production-shaped
version.

Run: python services/flink_jobs/feature_aggregator_py.py
"""
from __future__ import annotations
import json
import sys
import time
from collections import deque
from pathlib import Path

from kafka import KafkaConsumer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import get_redis  # noqa
from common.config import CFG  # noqa


WINDOW_SEC = 300


def main():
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
    print("Feature aggregator started")

    # Per-user sliding windows of (ts, count) tuples
    user_impr: dict[str, deque] = {}
    user_clicks: dict[str, deque] = {}
    last_flush = time.time()

    for msg in consumer:
        topic = msg.topic
        payload = msg.value
        uid = payload.get("user_id")
        if not uid:
            continue
        now = time.time()

        if topic == CFG.topic_impressions:
            user_impr.setdefault(uid, deque()).append(now)
        elif topic == CFG.topic_clicks:
            user_clicks.setdefault(uid, deque()).append(now)
        elif topic == CFG.topic_watches:
            # Watch events also tier-1 update happens at event collector,
            # but here we keep aggregate session_clicks count.
            pass

        # Periodically prune + flush to Redis
        if now - last_flush > 5:
            cutoff = now - WINDOW_SEC
            for uid, q in user_impr.items():
                while q and q[0] < cutoff:
                    q.popleft()
                imp = len(q)
                clk_q = user_clicks.get(uid, deque())
                while clk_q and clk_q[0] < cutoff:
                    clk_q.popleft()
                clk = len(clk_q)
                if imp > 0:
                    ctr = clk / imp
                    redis.set(f"user:{uid}:ctr_5min", f"{ctr:.4f}", ex=600)
                    redis.set(f"user:{uid}:impressions_5min", imp, ex=600)
            last_flush = now


if __name__ == "__main__":
    main()
