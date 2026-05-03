"""L1 ranker — lightweight MLP distilled from L2.

Why L1 exists: at serving time we can't afford to run the full DLRM+PLE on
1000 candidates. L1 takes 30 features, runs a small MLP, and cuts 1000 -> 200
in single-digit milliseconds.

Distillation:
    Generate (user, candidate_video) pairs by sampling impressions.
    For each pair, teacher = L2 click probability (after sigmoid).
    Student = small MLP, trained with KL divergence + small BCE on click label.

Features (subset of L2's, plus a couple cheap ones):
    Sparse hashed: user_id, video_id, channel_id, category, last_watched_video
    Dense: video_age, video_view_log, video_duration_log, position
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.clients import pg_cursor  # noqa
from common.config import CFG  # noqa
from common.featurizer import hash_bucket  # noqa
from services.training.l2_model import L2Ranker  # noqa
from services.training.train_l2_dlrm_ple import (  # noqa
    L2Dataset,
    N_BUCKETS,
    N_SPARSE_FEATURES,
    DENSE_DIM,
    collate,
    load_training_data,
)


# L1 has its own much smaller bucket space — speed matters here
L1_N_BUCKETS = 20_000
L1_SPARSE_FEATURES = 5
L1_DENSE_DIM = 4


class L1Ranker(nn.Module):
    """30-feature MLP. Single embedding table per sparse feature, small MLP."""

    def __init__(self, n_sparse: int, n_buckets: int, dense_dim: int, emb_dim: int = 16):
        super().__init__()
        self.sparse_emb = nn.Embedding(n_buckets * n_sparse, emb_dim)
        self.register_buffer(
            "feature_offsets",
            torch.arange(n_sparse, dtype=torch.long) * n_buckets,
        )
        self.n_sparse = n_sparse

        in_dim = n_sparse * emb_dim + dense_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, sparse_buckets, dense_features):
        offset = sparse_buckets + self.feature_offsets.unsqueeze(0)
        emb = self.sparse_emb(offset).flatten(1)
        x = torch.cat([emb, dense_features], dim=-1)
        return self.mlp(x).squeeze(-1)


def l1_featurize(row, user, video):
    """Cheaper feature set than L2 (5 sparse + 4 dense)."""
    sparse = [
        hash_bucket(f"user={row['user_id']}", L1_N_BUCKETS),
        hash_bucket(f"video={row['video_id']}", L1_N_BUCKETS),
        hash_bucket(f"channel={video['channel_id']}", L1_N_BUCKETS),
        hash_bucket(f"category={video['category']}", L1_N_BUCKETS),
        hash_bucket(f"lastwatch={row['last_watched']}", L1_N_BUCKETS),
    ]
    dense = [
        float(row["position"]) / 10.0,
        np.log1p(video["view_count"]) / 20.0,
        np.log1p(video["duration_sec"]) / 10.0,
        0.0,  # placeholder
    ]
    return sparse, dense


class L1DistillDataset(torch.utils.data.Dataset):
    """Wraps L2 training rows but featurizes for L1 and exposes click label."""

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

        # L1 features
        l1_sparse, l1_dense = l1_featurize(row, user, video)

        # L2 features (for teacher inference)
        from services.training.train_l2_dlrm_ple import featurize_row
        l2_sparse, l2_dense = featurize_row(row, user, video)

        return {
            "l1_sparse": l1_sparse,
            "l1_dense": l1_dense,
            "l2_sparse": l2_sparse,
            "l2_dense": l2_dense,
            "click": float(row["click"]),
        }


def collate_distill(batch):
    return {
        "l1_sparse": torch.tensor([b["l1_sparse"] for b in batch], dtype=torch.long),
        "l1_dense": torch.tensor([b["l1_dense"] for b in batch], dtype=torch.float32),
        "l2_sparse": torch.tensor([b["l2_sparse"] for b in batch], dtype=torch.long),
        "l2_dense": torch.tensor([b["l2_dense"] for b in batch], dtype=torch.float32),
        "click": torch.tensor([b["click"] for b in batch], dtype=torch.float32),
    }


def train(epochs: int = 4, batch_size: int = 1024, lr: float = 2e-3, kd_weight: float = 1.0):
    print("Loading data + frozen L2 teacher...")
    users, videos, rows = load_training_data()
    if not rows:
        raise SystemExit("No training data. Run the simulator and L2 trainer first.")

    teacher = L2Ranker(
        n_sparse_features=N_SPARSE_FEATURES,
        n_buckets=N_BUCKETS,
        dense_dim=DENSE_DIM,
        embedding_dim=32,
    )
    teacher.load_state_dict(torch.load(Path(CFG.model_dir) / "l2_dlrm_ple.pt", map_location="cpu"))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = L1Ranker(L1_SPARSE_FEATURES, L1_N_BUCKETS, L1_DENSE_DIM)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher.to(device)
    student.to(device)

    rng = np.random.default_rng(123)
    idx = rng.permutation(len(rows))
    split = int(0.9 * len(rows))
    train_rows = [rows[i] for i in idx[:split]]

    ds = L1DistillDataset(train_rows, users, videos)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_distill)

    opt = torch.optim.Adam(student.parameters(), lr=lr)

    for epoch in range(epochs):
        student.train()
        tot, tot_kd, tot_bce, n = 0.0, 0.0, 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                t_out = teacher(batch["l2_sparse"], batch["l2_dense"], training=False)
                t_p = torch.sigmoid(t_out["click_logit"])

            s_logit = student(batch["l1_sparse"], batch["l1_dense"])
            s_logp = F.logsigmoid(s_logit)
            s_log1mp = F.logsigmoid(-s_logit)
            # KL(teacher || student) for the Bernoulli teacher — equivalent to BCE
            # against soft targets, which is the standard distillation loss.
            kd = -(t_p * s_logp + (1 - t_p) * s_log1mp).mean()
            bce = F.binary_cross_entropy_with_logits(s_logit, batch["click"])
            loss = kd_weight * kd + 0.2 * bce

            opt.zero_grad()
            loss.backward()
            opt.step()

            bs = batch["click"].size(0)
            tot += loss.item() * bs
            tot_kd += kd.item() * bs
            tot_bce += bce.item() * bs
            n += bs

        print(f"Epoch {epoch + 1}: total={tot/n:.4f} kd={tot_kd/n:.4f} bce={tot_bce/n:.4f}")

    out = Path(CFG.model_dir) / "l1_ranker.pt"
    torch.save(student.state_dict(), out)
    print(f"Saved {out}")


if __name__ == "__main__":
    train()
