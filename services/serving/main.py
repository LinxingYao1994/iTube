"""Serving API. Orchestrates retrieval -> L1 -> L2, applies experiment
arm logic, hydrates final results with display metadata, and emits
impression events to Kafka."""
from __future__ import annotations
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaProducer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import get_redis, pg_cursor  # noqa
from common.config import CFG  # noqa
from common.schemas import RecommendationRequest  # noqa
from services.serving.experiment import assign_arm  # noqa


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict = {}


@app.on_event("startup")
def load():
    _state["http"] = httpx.AsyncClient(timeout=5.0)
    try:
        _state["kafka"] = KafkaProducer(
            bootstrap_servers=CFG.kafka_bootstrap,
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            linger_ms=10,
        )
    except Exception as e:
        print(f"Kafka unavailable, will skip event emission: {e}")
        _state["kafka"] = None


@app.on_event("shutdown")
async def shutdown():
    if "http" in _state:
        await _state["http"].aclose()
    if _state.get("kafka"):
        _state["kafka"].close()


def get_video_metadata(video_ids: list[str]) -> dict[str, dict]:
    """Hydrate display metadata. In production this is a separate microservice."""
    if not video_ids:
        return {}
    with pg_cursor(dict_rows=True) as cur:
        cur.execute(
            "SELECT video_id, title, channel_title, duration_sec FROM videos "
            "WHERE video_id = ANY(%s)",
            (video_ids,),
        )
        return {r["video_id"]: dict(r) for r in cur.fetchall()}


def get_last_watched(user_id: str) -> str:
    r = get_redis()
    recent = r.lrange(f"user:{user_id}:recent_watches", 0, 0)
    if recent:
        return recent[0]
    with pg_cursor(dict_rows=True) as cur:
        cur.execute(
            "SELECT video_id FROM interactions WHERE user_id = %s "
            "AND event_type = 'watch' AND watch_seconds > 30 "
            "ORDER BY ts DESC LIMIT 1",
            (user_id,),
        )
        row = cur.fetchone()
    return row["video_id"] if row else "<NONE>"


def get_realtime_features(user_id: str) -> dict:
    """Fetch tier-1 real-time features from Redis for use in L1/L2 ranking."""
    r = get_redis()
    ctr_raw  = r.get(f"user:{user_id}:ctr_5min")
    sess_raw = r.get(f"user:{user_id}:session_clicks")
    return {
        "ctr_5min":      float(ctr_raw)  if ctr_raw  else 0.0,
        "session_clicks": int(sess_raw)  if sess_raw else 0,
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/random-user")
def random_user():
    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT user_id FROM users ORDER BY RANDOM() LIMIT 1")
        row = cur.fetchone()
    return {"user_id": row["user_id"] if row else None}


@app.post("/recommend")
async def recommend(req: RecommendationRequest):
    request_id = req.request_id or str(uuid.uuid4())

    # Experiment arm. For the MVP the only experiment toggles whether L2
    # uses watch-time-weighted blending vs click-only.
    arm = assign_arm(req.user_id, req.experiment_id or "default",
                     {"control": 500, "treatment": 500})

    timing = {}
    http: httpx.AsyncClient = _state["http"]

    # Stage 1: retrieval
    t0 = time.perf_counter()
    r = await http.get(f"{CFG.retrieval_url}/retrieve",
                       params={"user_id": req.user_id, "k": CFG.retrieval_k})
    r.raise_for_status()
    candidates = r.json()["candidates"]
    timing["retrieval_ms"] = (time.perf_counter() - t0) * 1000

    if not candidates:
        return {"request_id": request_id, "user_id": req.user_id, "experiment_arm": arm,
                "items": [], "timing_ms": timing}

    # Augment with positions (sorted by retrieval score so position 0 = best)
    for i, c in enumerate(candidates):
        c["position"] = i

    last_watched = get_last_watched(req.user_id)
    rt_feats     = get_realtime_features(req.user_id)

    # Stage 2: L1
    t0 = time.perf_counter()
    r = await http.post(f"{CFG.l1_url}/rank", json={
        "user_id":       req.user_id,
        "last_watched":  last_watched,
        "candidates":    candidates,
        "top_k":         CFG.l1_k,
        "ctr_5min":      rt_feats["ctr_5min"],
        "session_clicks": rt_feats["session_clicks"],
    })
    r.raise_for_status()
    l1_out = r.json()["ranked"]
    for i, c in enumerate(l1_out):
        c["position"] = i
    timing["l1_ms"] = (time.perf_counter() - t0) * 1000

    # Stage 3: L2
    t0 = time.perf_counter()
    r = await http.post(f"{CFG.l2_url}/rank", json={
        "user_id":       req.user_id,
        "last_watched":  last_watched,
        "candidates":    l1_out,
        "top_k":         req.n,
        "ctr_5min":      rt_feats["ctr_5min"],
        "session_clicks": rt_feats["session_clicks"],
    })
    r.raise_for_status()
    l2_out = r.json()["ranked"]
    timing["l2_ms"] = (time.perf_counter() - t0) * 1000

    # Hydrate display metadata
    meta = get_video_metadata([c["video_id"] for c in l2_out])
    items = []
    for pos, c in enumerate(l2_out):
        m = meta.get(c["video_id"], {})
        items.append({
            **c,
            "position": pos,
            "title": m.get("title", "(unknown)"),
            "channel_title": m.get("channel_title", ""),
            "duration_sec": m.get("duration_sec", 0),
        })

    # Emit impression events to Kafka (non-blocking — failures don't break serving)
    if _state.get("kafka"):
        try:
            for item in items:
                _state["kafka"].send(CFG.topic_impressions, {
                    "user_id": req.user_id,
                    "request_id": request_id,
                    "video_id": item["video_id"],
                    "position": item["position"],
                    "experiment_arm": arm,
                    "ts": time.time(),
                })
        except Exception as e:
            print(f"Kafka emit failed: {e}")

    return {
        "request_id": request_id,
        "user_id": req.user_id,
        "experiment_arm": arm,
        "items": items,
        "timing_ms": timing,
    }
