"""Train the L2 ranker.

Training data is constructed from impressions joined with their downstream
events (click, watch, like) by request_id + video_id.

Labels:
    click   = 1 if matched click event, else 0
    watch   = log1p(watch_seconds) if matched, else 0  (regression)
    like    = 1 if matched like event, else 0

Sparse features (hashed):
    user_id, video_id, channel_id, category, country, age_bucket,
    last_watched_video_id (most recent in user history)

Dense features:
    position                — 0..session_size-1 (used for debiasing tower at train)
    video_age_days          — days since publish
    video_view_log          — log1p(view_count)
    video_duration_log      — log1p(duration_sec)
    user_lifetime_watch_log — log1p(lifetime_watch_count)
    ctr_30d                 — placeholder, will be 0 for synthetic data initially

Loss:
    L = BCE(click) + MSE(watch_pred, log1p(watch_seconds)) * 0.5 + BCE(like) * 0.3
"""
from __future__ import annotations
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import pg_cursor  # noqa
from common.config import CFG  # noqa
from common.featurizer import hash_bucket  # noqa
from services.training.l2_model import L2Ranker  # noqa


N_SPARSE_FEATURES = 7
N_BUCKETS = 100_000
DENSE_DIM = 6


def load_training_data():
    """Build per-impression rows joined to downstream outcomes."""
    print("Loading users + videos + interactions for L2 training...")

    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT user_id, country, age_bucket FROM users")
        users = {r["user_id"]: r for r in cur.fetchall()}

        cur.execute(
            "SELECT video_id, channel_id, category, view_count, duration_sec, published_at "
            "FROM videos"
        )
        videos = {}
        for r in cur.fetchall():
            videos[r["video_id"]] = {
                "channel_id": r["channel_id"] or "<UNK>",
                "category": r["category"] or "<UNK>",
                "view_count": int(r["view_count"] or 0),
                "duration_sec": int(r["duration_sec"] or 600),
                "published_at": r["published_at"],
            }

        cur.execute(
            """
            SELECT user_id, video_id, request_id, event_type, position, watch_seconds, ts
            FROM interactions
            ORDER BY user_id, ts
            """
        )
        events = cur.fetchall()

    # Group by (request_id, video_id) -> {impression_pos, click, watch_sec, like}
    keyed: dict[tuple[str, str], dict] = defaultdict(dict)
    keyed_user_ts: dict[tuple[str, str], tuple[str, datetime]] = {}
    user_history: dict[str, list[str]] = defaultdict(list)

    impressions_in_order = []
    for e in events:
        key = (e["request_id"], e["video_id"])
        if e["event_type"] == "impression":
            keyed[key]["position"] = e["position"]
            keyed_user_ts[key] = (e["user_id"], e["ts"])
            impressions_in_order.append((key, e["user_id"], e["ts"]))
        elif e["event_type"] == "click":
            keyed[key]["click"] = 1
        elif e["event_type"] == "watch":
            keyed[key]["watch_seconds"] = float(e["watch_seconds"] or 0.0)
        elif e["event_type"] == "like":
            keyed[key]["like"] = 1

    # Build time-aware history snapshot per impression. Walk impressions in
    # time order; user_history accumulates as we go. Each impression captures
    # the user's most-recent watch BEFORE this impression.
    rows = []
    impressions_in_order.sort(key=lambda t: t[2])
    for key, uid, ts in impressions_in_order:
        v = keyed[key]
        last_watched = user_history[uid][-1] if user_history[uid] else "<NONE>"
        rows.append({
            "user_id": uid,
            "video_id": key[1],
            "position": v.get("position", 0),
            "click": v.get("click", 0),
            "watch_seconds": v.get("watch_seconds", 0.0),
            "like": v.get("like", 0),
            "last_watched": last_watched,
            "ts": ts,
        })
        # If this impression resulted in a watch, append to history
        if v.get("watch_seconds", 0.0) > 30:
            user_history[uid].append(key[1])

    print(f"  Built {len(rows)} training rows")
    pos_rate = np.mean([r["click"] for r in rows]) if rows else 0
    print(f"  Click rate: {pos_rate:.3f}")
    return users, videos, rows


def featurize_row(row, user, video):
    sparse = [
        hash_bucket(f"user={row['user_id']}", N_BUCKETS),
        hash_bucket(f"video={row['video_id']}", N_BUCKETS),
        hash_bucket(f"channel={video['channel_id']}", N_BUCKETS),
        hash_bucket(f"category={video['category']}", N_BUCKETS),
        hash_bucket(f"country={user['country']}", N_BUCKETS),
        hash_bucket(f"age={user['age_bucket']}", N_BUCKETS),
        hash_bucket(f"lastwatch={row['last_watched']}", N_BUCKETS),
    ]

    pub = video["published_at"]
    age_days = (datetime.utcnow() - pub.replace(tzinfo=None)).days if pub else 365

    dense = [
        float(row["position"]) / 10.0,
        np.log1p(max(age_days, 0)) / 10.0,
        np.log1p(video["view_count"]) / 20.0,
        np.log1p(video["duration_sec"]) / 10.0,
        0.0,                               # user_lifetime_watch_log placeholder
        0.0,                               # ctr_30d placeholder
    ]
    return sparse, dense


class L2Dataset(Dataset):
    def __init__(self, rows, users, videos):
        self.rows = rows
        self.users = users
        self.videos = videos

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        user = self.users[row["user_id"]]
        video = self.videos[row["video_id"]]
        sparse, dense = featurize_row(row, user, video)
        return {
            "sparse": sparse,
            "dense": dense,
            "position": row["position"],
            "click": float(row["click"]),
            "watch_log": float(np.log1p(row["watch_seconds"])),
            "like": float(row["like"]),
        }


def collate(batch):
    return {
        "sparse": torch.tensor([b["sparse"] for b in batch], dtype=torch.long),
        "dense": torch.tensor([b["dense"] for b in batch], dtype=torch.float32),
        "position": torch.tensor([b["position"] for b in batch], dtype=torch.long),
        "click": torch.tensor([b["click"] for b in batch], dtype=torch.float32),
        "watch_log": torch.tensor([b["watch_log"] for b in batch], dtype=torch.float32),
        "like": torch.tensor([b["like"] for b in batch], dtype=torch.float32),
    }


def train(epochs: int = 5, batch_size: int = 512, lr: float = 1e-3):
    users, videos, rows = load_training_data()
    if not rows:
        raise SystemExit("No training data. Run the simulator first.")

    # Train/val split
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(rows))
    split = int(0.9 * len(rows))
    train_rows = [rows[i] for i in idx[:split]]
    val_rows = [rows[i] for i in idx[split:]]

    train_ds = L2Dataset(train_rows, users, videos)
    val_ds = L2Dataset(val_rows, users, videos)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    model = L2Ranker(
        n_sparse_features=N_SPARSE_FEATURES,
        n_buckets=N_BUCKETS,
        dense_dim=DENSE_DIM,
        embedding_dim=32,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_l = total_lc = total_lw = total_ll = 0.0
        n = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["sparse"], batch["dense"], batch["position"], training=True)

            loss_click = F.binary_cross_entropy_with_logits(out["click_logit"], batch["click"])
            # Watch regression only on clicked rows — otherwise the model
            # learns "predict 0 for everything not clicked" trivially.
            click_mask = batch["click"] > 0.5
            if click_mask.any():
                loss_watch = F.mse_loss(
                    out["watch_pred"][click_mask],
                    batch["watch_log"][click_mask],
                )
            else:
                loss_watch = torch.tensor(0.0, device=device)
            loss_like = F.binary_cross_entropy_with_logits(out["like_logit"], batch["like"])

            loss = loss_click + 0.5 * loss_watch + 0.3 * loss_like
            opt.zero_grad()
            loss.backward()
            opt.step()

            bs = batch["click"].size(0)
            total_l += loss.item() * bs
            total_lc += loss_click.item() * bs
            total_lw += loss_watch.item() * bs
            total_ll += loss_like.item() * bs
            n += bs

        # Validation: AUC-ish metric (mean predicted prob on positives vs negatives)
        model.eval()
        with torch.no_grad():
            pos_scores, neg_scores = [], []
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(batch["sparse"], batch["dense"], training=False)
                p = torch.sigmoid(out["click_logit"])
                pos_scores.extend(p[batch["click"] > 0.5].cpu().tolist())
                neg_scores.extend(p[batch["click"] <= 0.5].cpu().tolist())
            mean_pos = np.mean(pos_scores) if pos_scores else 0
            mean_neg = np.mean(neg_scores) if neg_scores else 0

        print(f"Epoch {epoch + 1}: loss={total_l/n:.4f} "
              f"(click={total_lc/n:.4f} watch={total_lw/n:.4f} like={total_ll/n:.4f}) "
              f"val_p@click_pos={mean_pos:.3f} val_p@click_neg={mean_neg:.3f}")

    model_dir = Path(CFG.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "l2_dlrm_ple.pt")
    print(f"Saved {model_dir / 'l2_dlrm_ple.pt'}")


if __name__ == "__main__":
    train()
