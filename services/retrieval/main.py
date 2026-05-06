"""Retrieval service.

Loads the trained user tower + FAISS index. At request time:
  1. Hydrate user features (Postgres tier-2 + Redis tier-1)
  2. Run user tower -> 64-d query
  3. Blend query with session embedding (mean of recently-watched item vectors)
  4. FAISS search -> top-K candidate video_ids with scores

Session-embedding blend:
  The FAISS index stores item embeddings. We reconstruct the embeddings for
  the user's last N watched videos and take their mean as a "session vector".
  Blending it with the user-tower output shifts the query toward the user's
  current session interest without retraining:

      q_final = normalise((1-α)·q_tower + α·q_session)

  α scales linearly from 0 → MAX_ALPHA as history grows from 0 → 5 videos,
  so cold users still get the tower-only query.
"""
from __future__ import annotations
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import get_redis, pg_cursor  # noqa
from common.config import CFG  # noqa
from common.featurizer import hash_bucket  # noqa
from services.training.train_two_tower import (  # noqa
    HISTORY_LEN,
    N_AGE_BUCKETS,
    N_CHANNEL_BUCKETS,
    N_CATEGORY_BUCKETS,
    N_COUNTRY_BUCKETS,
    N_USER_BUCKETS,
    N_VIDEO_BUCKETS,
)
from services.training.two_tower_model import ItemTower, TwoTower, UserTower  # noqa

MAX_ALPHA = 0.35   # maximum session-blend weight (reached after 5+ watches)

app = FastAPI()
_state: dict = {}


@app.on_event("startup")
def load():
    model_dir = Path(CFG.model_dir)

    user_tower = UserTower(N_USER_BUCKETS, N_COUNTRY_BUCKETS, N_AGE_BUCKETS, N_VIDEO_BUCKETS,
                           embedding_dim=CFG.embedding_dim, history_len=HISTORY_LEN)
    item_tower = ItemTower(N_VIDEO_BUCKETS, N_CHANNEL_BUCKETS, N_CATEGORY_BUCKETS,
                           tag_vector_dim=CFG.tag_vector_dim, embedding_dim=CFG.embedding_dim)
    tt = TwoTower(user_tower, item_tower)
    tt.load_state_dict(torch.load(model_dir / "two_tower.pt", map_location="cpu"))
    tt.eval()

    index    = faiss.read_index(str(model_dir / "faiss.index"))
    video_ids = np.load(model_dir / "video_id_lookup.npy", allow_pickle=True).tolist()

    _state["model"]      = tt
    _state["index"]      = index
    _state["video_ids"]  = video_ids
    # Reverse map for O(1) session-embedding lookup
    _state["vid_to_idx"] = {vid: i for i, vid in enumerate(video_ids)}
    print(f"Loaded retrieval: {index.ntotal} vectors")


def get_user_features(user_id: str) -> dict:
    """Tier-2 (Postgres) for stable attrs, tier-1 (Redis) for recent history."""
    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT country, age_bucket FROM users WHERE user_id = %s", (user_id,))
        row = cur.fetchone()
    if not row:
        row = {"country": "<UNK>", "age_bucket": 0}

    r = get_redis()
    history = r.lrange(f"user:{user_id}:recent_watches", 0, HISTORY_LEN - 1) or []
    if not history:
        with pg_cursor(dict_rows=True) as cur:
            cur.execute(
                """
                SELECT video_id FROM interactions
                WHERE user_id = %s AND event_type = 'watch' AND watch_seconds > 30
                ORDER BY ts DESC LIMIT %s
                """,
                (user_id, HISTORY_LEN),
            )
            history = [r["video_id"] for r in cur.fetchall()]

    return {
        "country":    row["country"] or "<UNK>",
        "age_bucket": min(row["age_bucket"] or 0, N_AGE_BUCKETS - 1),
        "history":    history,
    }


def _session_blend(q: np.ndarray, history: list[str]) -> np.ndarray:
    """Blend the tower query with the mean embedding of recently-watched videos.

    Uses IndexFlatIP.reconstruct() — O(1) per vector, no extra storage needed.
    Returns a new L2-normalised query (same shape as input).
    """
    vid_to_idx = _state["vid_to_idx"]
    index      = _state["index"]

    idxs = [vid_to_idx[v] for v in history[:10] if v in vid_to_idx]
    if not idxs:
        return q

    recent_embs = np.stack([index.reconstruct(i) for i in idxs]).astype(np.float32)
    session_emb = recent_embs.mean(axis=0)
    norm = np.linalg.norm(session_emb)
    if norm < 1e-6:
        return q
    session_emb /= norm

    # α ramps linearly: 0 watches → 0, 5+ watches → MAX_ALPHA
    alpha = MAX_ALPHA * min(len(idxs), 5) / 5.0
    blended = (1.0 - alpha) * q + alpha * session_emb
    blended /= np.linalg.norm(blended)
    return blended


@app.get("/health")
def health():
    return {"ok": True, "n_videos": _state["index"].ntotal if "index" in _state else 0}


@app.get("/retrieve")
def retrieve(user_id: str, k: int = CFG.retrieval_k):
    if "model" not in _state:
        raise HTTPException(503, "model not loaded")

    feats = get_user_features(user_id)

    user_bucket    = torch.tensor([hash_bucket(f"user={user_id}",         N_USER_BUCKETS)],    dtype=torch.long)
    country_bucket = torch.tensor([hash_bucket(f"country={feats['country']}", N_COUNTRY_BUCKETS)], dtype=torch.long)
    age_bucket     = torch.tensor([feats["age_bucket"]],                                        dtype=torch.long)

    history_buckets = [0] * HISTORY_LEN
    for i, vid in enumerate(feats["history"][:HISTORY_LEN]):
        history_buckets[i] = hash_bucket(f"video={vid}", N_VIDEO_BUCKETS)
    history_buckets = torch.tensor([history_buckets], dtype=torch.long)

    with torch.no_grad():
        q = _state["model"].user_tower(user_bucket, country_bucket, age_bucket, history_buckets)
        q = q.cpu().numpy().astype(np.float32)   # (1, 64)

    # Shift query toward current session interest
    q = _session_blend(q, feats["history"])

    scores, idxs = _state["index"].search(q if q.ndim == 2 else q[np.newaxis], k)
    video_ids = _state["video_ids"]
    out = [
        {"video_id": video_ids[i], "score": float(s)}
        for s, i in zip(scores[0], idxs[0])
        if i >= 0
    ]
    return {"user_id": user_id, "candidates": out}
