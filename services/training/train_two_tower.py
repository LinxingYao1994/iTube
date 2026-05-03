"""Train two-tower retrieval model and build a FAISS ANN index over all videos.

Inputs: positive (user, video) pairs from the `interactions` table where
event_type IN ('click', 'watch'). Watches with completion_pct < 0.1 are
filtered as accidental clicks.

Outputs:
    data/models/two_tower.pt        — model state dict
    data/models/faiss.index         — IVF-PQ index over item embeddings
    data/models/video_id_lookup.npy — index_pos -> video_id mapping
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import pg_cursor  # noqa: E402
from common.config import CFG  # noqa: E402
from common.featurizer import hash_bucket  # noqa: E402
from services.training.two_tower_model import (  # noqa: E402
    ItemTower,
    TwoTower,
    UserTower,
)


# Bucket sizes — keep modest so embeddings are learnable on synthetic data
N_USER_BUCKETS = 50_000
N_VIDEO_BUCKETS = 50_000
N_CHANNEL_BUCKETS = 5_000
N_CATEGORY_BUCKETS = 200
N_COUNTRY_BUCKETS = 200
N_AGE_BUCKETS = 10
HISTORY_LEN = 10


class PairDataset(Dataset):
    """Each item: (user_features, positive_video_features, log_q)."""

    def __init__(self, pairs, user_lookup, video_lookup, video_freq, total_pos):
        self.pairs = pairs
        self.user_lookup = user_lookup
        self.video_lookup = video_lookup
        self.video_freq = video_freq
        self.total_pos = total_pos

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        user_id, video_id, history = self.pairs[idx]
        u = self.user_lookup[user_id]
        v = self.video_lookup[video_id]

        history_buckets = [0] * HISTORY_LEN
        for i, h_vid in enumerate(history[:HISTORY_LEN]):
            history_buckets[i] = hash_bucket(f"video={h_vid}", N_VIDEO_BUCKETS)

        # Sampling probability for log-Q correction.
        # Approximate q(item) by item's frequency in the positive pool.
        log_q = float(np.log(self.video_freq[video_id] / self.total_pos))

        return {
            "user_bucket": hash_bucket(f"user={user_id}", N_USER_BUCKETS),
            "country_bucket": hash_bucket(f"country={u['country']}", N_COUNTRY_BUCKETS),
            "age_bucket": min(u["age_bucket"], N_AGE_BUCKETS - 1),
            "history_buckets": history_buckets,
            "video_bucket": hash_bucket(f"video={video_id}", N_VIDEO_BUCKETS),
            "channel_bucket": hash_bucket(f"channel={v['channel_id']}", N_CHANNEL_BUCKETS),
            "category_bucket": hash_bucket(f"category={v['category']}", N_CATEGORY_BUCKETS),
            "tag_vector": v["tag_vector"],
            "log_q": log_q,
        }


def collate(batch):
    out = {
        "user_bucket": torch.tensor([b["user_bucket"] for b in batch], dtype=torch.long),
        "country_bucket": torch.tensor([b["country_bucket"] for b in batch], dtype=torch.long),
        "age_bucket": torch.tensor([b["age_bucket"] for b in batch], dtype=torch.long),
        "history_buckets": torch.tensor([b["history_buckets"] for b in batch], dtype=torch.long),
        "video_bucket": torch.tensor([b["video_bucket"] for b in batch], dtype=torch.long),
        "channel_bucket": torch.tensor([b["channel_bucket"] for b in batch], dtype=torch.long),
        "category_bucket": torch.tensor([b["category_bucket"] for b in batch], dtype=torch.long),
        "tag_vector": torch.tensor(np.stack([b["tag_vector"] for b in batch]), dtype=torch.float32),
        "log_q": torch.tensor([b["log_q"] for b in batch], dtype=torch.float32),
    }
    return out


def load_data():
    """Load users, videos, and positive pairs."""
    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT user_id, country, age_bucket FROM users")
        users = {r["user_id"]: r for r in cur.fetchall()}

        cur.execute(
            "SELECT video_id, channel_id, category, tag_vector "
            "FROM videos WHERE tag_vector IS NOT NULL"
        )
        videos = {}
        for r in cur.fetchall():
            videos[r["video_id"]] = {
                "channel_id": r["channel_id"] or "<UNK>",
                "category": r["category"] or "<UNK>",
                "tag_vector": np.array(r["tag_vector"], dtype=np.float32),
            }

        # Positive pairs: clicks + completed watches
        cur.execute(
            """
            SELECT user_id, video_id, ts
            FROM interactions
            WHERE event_type = 'click'
               OR (event_type = 'watch' AND watch_seconds > 30)
            ORDER BY user_id, ts
            """
        )
        rows = cur.fetchall()

    # Build per-user history sequences (most-recent N before each pair)
    pairs = []
    user_history: dict[str, list[str]] = {}
    for r in rows:
        uid = r["user_id"]
        vid = r["video_id"]
        hist = list(reversed(user_history.get(uid, [])))[:HISTORY_LEN]
        pairs.append((uid, vid, hist))
        user_history.setdefault(uid, []).append(vid)

    video_freq = Counter(p[1] for p in pairs)
    return users, videos, pairs, video_freq


def train(epochs: int = 5, batch_size: int = 512, lr: float = 1e-3):
    print("Loading data...")
    users, videos, pairs, video_freq = load_data()
    print(f"  {len(users)} users, {len(videos)} videos, {len(pairs)} positive pairs")

    if not pairs:
        raise SystemExit("No positive pairs. Run the simulator first.")

    ds = PairDataset(pairs, users, videos, video_freq, total_pos=len(pairs))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)

    user_tower = UserTower(N_USER_BUCKETS, N_COUNTRY_BUCKETS, N_AGE_BUCKETS, N_VIDEO_BUCKETS,
                           embedding_dim=CFG.embedding_dim, history_len=HISTORY_LEN)
    item_tower = ItemTower(N_VIDEO_BUCKETS, N_CHANNEL_BUCKETS, N_CATEGORY_BUCKETS,
                           tag_vector_dim=CFG.tag_vector_dim, embedding_dim=CFG.embedding_dim)
    model = TwoTower(user_tower, item_tower, temperature=0.1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            user_feats = {
                "user_bucket": batch["user_bucket"],
                "country_bucket": batch["country_bucket"],
                "age_bucket": batch["age_bucket"],
                "history_buckets": batch["history_buckets"],
            }
            item_feats = {
                "video_bucket": batch["video_bucket"],
                "channel_bucket": batch["channel_bucket"],
                "category_bucket": batch["category_bucket"],
                "tag_vector": batch["tag_vector"],
            }
            loss, acc = model.loss(user_feats, item_feats, batch["log_q"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * batch["user_bucket"].size(0)
            total_acc += acc.item() * batch["user_bucket"].size(0)
            n += batch["user_bucket"].size(0)
        print(f"Epoch {epoch + 1}: loss={total_loss / n:.4f}  in_batch_top1={total_acc / n:.4f}")

    # Save
    model_dir = Path(CFG.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "two_tower.pt")
    print(f"Saved {model_dir / 'two_tower.pt'}")

    # Build FAISS index over all video embeddings
    build_index(model.item_tower, videos, model_dir)


def build_index(item_tower, videos: dict, model_dir: Path):
    import faiss
    item_tower.eval()
    device = next(item_tower.parameters()).device

    video_ids = list(videos.keys())
    vecs = []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(video_ids), bs):
            chunk = video_ids[i:i + bs]
            v_b = torch.tensor(
                [hash_bucket(f"video={vid}", N_VIDEO_BUCKETS) for vid in chunk],
                dtype=torch.long, device=device,
            )
            c_b = torch.tensor(
                [hash_bucket(f"channel={videos[vid]['channel_id']}", N_CHANNEL_BUCKETS) for vid in chunk],
                dtype=torch.long, device=device,
            )
            cat_b = torch.tensor(
                [hash_bucket(f"category={videos[vid]['category']}", N_CATEGORY_BUCKETS) for vid in chunk],
                dtype=torch.long, device=device,
            )
            tag = torch.tensor(
                np.stack([videos[vid]["tag_vector"] for vid in chunk]),
                dtype=torch.float32, device=device,
            )
            emb = item_tower(v_b, c_b, cat_b, tag).cpu().numpy()
            vecs.append(emb)

    vecs = np.concatenate(vecs).astype(np.float32)
    print(f"Built {vecs.shape} item embeddings")

    # IVF-PQ for the realistic flavor; for 5K items, IndexFlatIP is plenty.
    # Use Flat for the MVP — sub-millisecond on this scale and removes the
    # train-step requirement of IVF.
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(model_dir / "faiss.index"))
    np.save(model_dir / "video_id_lookup.npy", np.array(video_ids))
    print(f"FAISS index saved: {len(video_ids)} vectors")


if __name__ == "__main__":
    train()
