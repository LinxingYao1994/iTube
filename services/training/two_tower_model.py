"""Two-tower retrieval model.

Architecture:
    UserTower(user_id_emb, country_emb, age_emb, recent_history_emb_avg)
        -> MLP -> L2-normalized 64-d vector
    ItemTower(video_id_emb, channel_emb, category_emb, tag_vector_dense)
        -> MLP -> L2-normalized 64-d vector

Training:
    InfoNCE with in-batch negatives.
    Log-Q correction: subtract log(sampling_prob) from the logits to debias
    toward popular items being treated as harder negatives. This is the
    standard correction from the YouTube two-tower paper.

Serving:
    User tower runs at request time -> 64-d query.
    Item tower runs offline -> all video vectors built into a FAISS index.
    Retrieval = ANN search.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    def __init__(
        self,
        n_user_buckets: int,
        n_country_buckets: int,
        n_age_buckets: int,
        n_video_buckets: int,            # for embedding recent watch history
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        history_len: int = 10,
    ):
        super().__init__()
        self.user_emb = nn.Embedding(n_user_buckets, embedding_dim)
        self.country_emb = nn.Embedding(n_country_buckets, 16)
        self.age_emb = nn.Embedding(n_age_buckets, 8)
        self.history_emb = nn.Embedding(n_video_buckets, embedding_dim, padding_idx=0)
        self.history_len = history_len

        in_dim = embedding_dim + 16 + 8 + embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, user_bucket, country_bucket, age_bucket, history_buckets):
        """
        user_bucket:    (B,)    long
        country_bucket: (B,)    long
        age_bucket:     (B,)    long
        history_buckets:(B, H)  long, padding_idx=0
        """
        u = self.user_emb(user_bucket)
        c = self.country_emb(country_bucket)
        a = self.age_emb(age_bucket)
        h = self.history_emb(history_buckets)         # (B, H, D)
        # Mean-pool history, ignoring padding
        mask = (history_buckets != 0).float().unsqueeze(-1)
        h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        x = torch.cat([u, c, a, h], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, dim=-1)


class ItemTower(nn.Module):
    def __init__(
        self,
        n_video_buckets: int,
        n_channel_buckets: int,
        n_category_buckets: int,
        tag_vector_dim: int = 32,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.video_emb = nn.Embedding(n_video_buckets, embedding_dim)
        self.channel_emb = nn.Embedding(n_channel_buckets, 32)
        self.category_emb = nn.Embedding(n_category_buckets, 8)

        in_dim = embedding_dim + 32 + 8 + tag_vector_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, video_bucket, channel_bucket, category_bucket, tag_vector):
        v = self.video_emb(video_bucket)
        c = self.channel_emb(channel_bucket)
        cat = self.category_emb(category_bucket)
        x = torch.cat([v, c, cat, tag_vector], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, dim=-1)


class TwoTower(nn.Module):
    """Wrapper that owns both towers and the InfoNCE loss with log-Q correction."""

    def __init__(self, user_tower: UserTower, item_tower: ItemTower, temperature: float = 0.1):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower
        self.temperature = temperature

    def loss(self, user_features, pos_item_features, log_q):
        """
        user_features:      dict of tensors for the user tower
        pos_item_features:  dict of tensors for the item tower (positives)
        log_q:              (B,) log of sampling probability for each positive item.
                            Computed as log(item_freq / total_impressions).

        We use in-batch negatives: for each row, the positive is its own
        diagonal entry, all other rows in the batch are negatives.

        Log-Q correction: subtract log_q from logits so popular items
        (which are oversampled as in-batch negatives) don't get over-penalized.
        """
        u = self.user_tower(**user_features)             # (B, D)
        v = self.item_tower(**pos_item_features)         # (B, D)

        # Cosine similarity (vectors are L2-normalized) / temperature
        logits = (u @ v.t()) / self.temperature          # (B, B)

        # Log-Q correction applied along the *item* axis (columns)
        # Each column corresponds to an item; subtract its log_q.
        logits = logits - log_q.unsqueeze(0)             # broadcast to (B, B)

        # Targets: identity — row i's positive is column i.
        targets = torch.arange(logits.size(0), device=logits.device)
        loss = F.cross_entropy(logits, targets)

        # Diagnostic: top-1 accuracy on the in-batch task
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == targets).float().mean()
        return loss, acc
