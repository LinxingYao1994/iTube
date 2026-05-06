"""L2 ranker service — DLRM+PLE, scores 200 -> top 20."""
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
from services.training.l2_model import L2Ranker  # noqa
from services.training.train_l2_dlrm_ple import (  # noqa
    DENSE_DIM,
    N_BUCKETS,
    N_SPARSE_FEATURES,
)


app = FastAPI()
_state: dict = {}


@app.on_event("startup")
def load():
    model = L2Ranker(
        n_sparse_features=N_SPARSE_FEATURES,
        n_buckets=N_BUCKETS,
        dense_dim=DENSE_DIM,
        embedding_dim=32,
    )
    model.load_state_dict(torch.load(Path(CFG.model_dir) / "l2_dlrm_ple.pt", map_location="cpu"))
    model.eval()
    _state["model"] = model

    with pg_cursor(dict_rows=True) as cur:
        cur.execute(
            "SELECT video_id, channel_id, category, view_count, duration_sec, published_at FROM videos"
        )
        _state["video_meta"] = {r["video_id"]: r for r in cur.fetchall()}
        cur.execute("SELECT user_id, country, age_bucket FROM users")
        _state["user_meta"] = {r["user_id"]: r for r in cur.fetchall()}

    print(f"L2 loaded; {len(_state['video_meta'])} videos, {len(_state['user_meta'])} users cached")


class L2Request(BaseModel):
    user_id: str
    last_watched: str = "<NONE>"
    candidates: list[dict]                 # [{video_id, position, l1_score, ...}]
    top_k: int = CFG.l2_k
    ctr_5min: float = 0.0                  # real-time 5-min CTR from Redis
    session_clicks: int = 0                # clicks in current 30-min session


@app.post("/rank")
def rank(req: L2Request):
    if "model" not in _state:
        raise HTTPException(503, "model not loaded")
    user = _state["user_meta"].get(req.user_id) or {"country": "<UNK>", "age_bucket": 0}
    meta = _state["video_meta"]
    now = datetime.utcnow()

    sparse_rows, dense_rows, valid = [], [], []
    for i, c in enumerate(req.candidates):
        vid = c["video_id"]
        if vid not in meta:
            continue
        v = meta[vid]
        pub = v["published_at"]
        age_days = (now - pub.replace(tzinfo=None)).days if pub else 365

        sparse_rows.append([
            hash_bucket(f"user={req.user_id}", N_BUCKETS),
            hash_bucket(f"video={vid}", N_BUCKETS),
            hash_bucket(f"channel={v['channel_id'] or '<UNK>'}", N_BUCKETS),
            hash_bucket(f"category={v['category'] or '<UNK>'}", N_BUCKETS),
            hash_bucket(f"country={user['country']}", N_BUCKETS),
            hash_bucket(f"age={user['age_bucket']}", N_BUCKETS),
            hash_bucket(f"lastwatch={req.last_watched}", N_BUCKETS),
        ])
        dense_rows.append([
            float(c.get("position", 0)) / 10.0,
            float(np.log1p(max(age_days, 0)) / 10.0),
            float(np.log1p(v["view_count"] or 0) / 20.0),
            float(np.log1p(v["duration_sec"] or 600) / 10.0),
            float(np.log1p(req.session_clicks) / 10.0),  # replaces user_lifetime_watch_log placeholder
            float(req.ctr_5min),                          # replaces ctr_30d placeholder
        ])
        valid.append(i)

    if not sparse_rows:
        return {"ranked": []}

    sparse = torch.tensor(sparse_rows, dtype=torch.long)
    dense = torch.tensor(dense_rows, dtype=torch.float32)
    with torch.no_grad():
        score, breakdown = _state["model"].serving_score(sparse, dense)
        score = score.cpu().numpy()
        p_click = breakdown["p_click"].cpu().numpy()
        e_watch = breakdown["e_watch"].cpu().numpy()
        p_like = breakdown["p_like"].cpu().numpy()

    items = []
    for i, idx in enumerate(valid):
        c = req.candidates[idx]
        items.append({
            "video_id": c["video_id"],
            "l2_score": float(score[i]),
            "p_click": float(p_click[i]),
            "e_watch": float(e_watch[i]),
            "p_like": float(p_like[i]),
            "retrieval_score": c.get("retrieval_score", 0.0),
            "l1_score": c.get("l1_score", 0.0),
        })

    items.sort(key=lambda x: -x["l2_score"])
    return {"ranked": items[: req.top_k]}
