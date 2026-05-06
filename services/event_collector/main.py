"""Event collector. Receives interaction events from the frontend, validates,
and emits to Kafka. The frontend posts here on every player event.

Why a separate service: the recommendation API should not be coupled to
the event ingestion path. They scale independently — a single recommend
call generates ~20 impressions, and each generates 0-1 clicks plus possibly
a watch event with periodic heartbeats. Even at MVP scale that's a different
load profile.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaProducer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import get_redis  # noqa
from common.config import CFG  # noqa
from common.schemas import ClickEvent, LikeEvent, WatchEvent  # noqa


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_state: dict = {}


@app.on_event("startup")
def init():
    try:
        _state["kafka"] = KafkaProducer(
            bootstrap_servers=CFG.kafka_bootstrap,
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            linger_ms=10,
        )
    except Exception as e:
        print(f"Kafka init failed: {e}")
        _state["kafka"] = None


def emit(topic: str, payload: dict):
    payload.setdefault("ts", time.time())
    if _state.get("kafka"):
        try:
            _state["kafka"].send(topic, payload)
        except Exception as e:
            print(f"emit failed: {e}")
    return {"ok": True}


@app.post("/events/click")
def click(e: ClickEvent):
    # Push to Redis tier-1 immediately — retrieval for the *next* request will
    # already see this video in the user's session history, biasing the query
    # toward the topic they just showed interest in.
    r = get_redis()
    watch_key = f"user:{e.user_id}:recent_watches"
    r.lpush(watch_key, e.video_id)
    r.ltrim(watch_key, 0, 19)
    r.expire(watch_key, 86400 * 30)
    # Session click counter (30-min window) — consumed by feature aggregator
    # and passed to L1/L2 as a dense feature.
    sess_key = f"user:{e.user_id}:session_clicks"
    r.incr(sess_key)
    r.expire(sess_key, 1800)
    return emit(CFG.topic_clicks, e.model_dump())


@app.post("/events/watch")
def watch(e: WatchEvent):
    # Mirror to Redis tier-1 immediately so the very next request sees this.
    # Flink is the durable path; Redis is the sub-millisecond serving path.
    if e.completion_pct > 0.1:
        r = get_redis()
        key = f"user:{e.user_id}:recent_watches"
        r.lpush(key, e.video_id)
        r.ltrim(key, 0, 19)
        r.expire(key, 86400 * 30)
    return emit(CFG.topic_watches, e.model_dump())


@app.post("/events/like")
def like(e: LikeEvent):
    return emit("rec.likes", e.model_dump())


@app.get("/health")
def health():
    return {"ok": True, "kafka": _state.get("kafka") is not None}
