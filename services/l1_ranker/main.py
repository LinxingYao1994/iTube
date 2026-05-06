"""L1 ranker service — scores ~1000 candidates, returns top 200."""
from __future__ import annotations
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import pg_cursor  # noqa
from common.config import CFG  # noqa
from common.featurizer import hash_bucket  # noqa
from services.training.train_l1_distill import (  # noqa
    L1_DENSE_DIM,
    L1_N_BUCKETS,
    L1_SPARSE_FEATURES,
    L1Ranker,
)


app = FastAPI()
_state: dict = {}


@app.on_event("startup")
def load():
    model = L1Ranker(L1_SPARSE_FEATURES, L1_N_BUCKETS, L1_DENSE_DIM)
    model.load_state_dict(torch.load(Path(CFG.model_dir) / "l1_ranker.pt", map_location="cpu"))
    model.eval()
    _state["model"] = model

    # Cache video metadata in-process — 5K rows is small
    with pg_cursor(dict_rows=True) as cur:
        cur.execute(
            "SELECT video_id, channel_id, category, view_count, duration_sec, published_at FROM videos"
        )
        _state["video_meta"] = {r["video_id"]: r for r in cur.fetchall()}
    print(f"L1 loaded; {len(_state['video_meta'])} videos cached")


class L1Request(BaseModel):
    user_id: str
    last_watched: str = "<NONE>"
    candidates: list[dict]                 # [{video_id, position}]
    top_k: int = CFG.l1_k
    ctr_5min: float = 0.0                  # real-time 5-min CTR from Redis
    session_clicks: int = 0                # clicks in current 30-min session


@app.post("/rank")
def rank(req: L1Request):
    if "model" not in _state:
        raise HTTPException(503, "model not loaded")
    meta = _state["video_meta"]

    sparse_rows = []
    dense_rows = []
    valid_idxs = []
    for i, c in enumerate(req.candidates):
        vid = c["video_id"]
        if vid not in meta:
            continue
        v = meta[vid]
        sparse_rows.append([
            hash_bucket(f"user={req.user_id}", L1_N_BUCKETS),
            hash_bucket(f"video={vid}", L1_N_BUCKETS),
            hash_bucket(f"channel={v['channel_id'] or '<UNK>'}", L1_N_BUCKETS),
            hash_bucket(f"category={v['category'] or '<UNK>'}", L1_N_BUCKETS),
            hash_bucket(f"lastwatch={req.last_watched}", L1_N_BUCKETS),
        ])
        dense_rows.append([
            float(c.get("position", 0)) / 10.0,
            float(np.log1p(v["view_count"] or 0) / 20.0),
            float(np.log1p(v["duration_sec"] or 600) / 10.0),
            float(req.ctr_5min),           # replaces 0.0 placeholder; >0 for active users
        ])
        valid_idxs.append(i)

    if not sparse_rows:
        return {"ranked": []}

    sparse = torch.tensor(sparse_rows, dtype=torch.long)
    dense = torch.tensor(dense_rows, dtype=torch.float32)
    with torch.no_grad():
        logits = _state["model"](sparse, dense).cpu().numpy()
    probs = 1 / (1 + np.exp(-logits))

    scored = sorted(
        [(req.candidates[i], float(p)) for i, p in zip(valid_idxs, probs)],
        key=lambda x: -x[1],
    )[: req.top_k]
    return {
        "ranked": [
            {"video_id": c["video_id"], "l1_score": s, "retrieval_score": c.get("score", 0.0)}
            for c, s in scored
        ]
    }
