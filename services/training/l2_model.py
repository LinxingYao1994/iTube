"""L2 ranker: DLRM backbone with PLE multi-task heads.

Architecture:

    Sparse features (user_id, video_id, channel, category, country, ...)
        -> Embedding lookup -> stacked dense vectors

    Dense features (ctr_30d, watch_pct_30d, position, video_age_days, ...)
        -> Dense MLP

    DLRM-style feature interaction:
        Take all pairwise dot products of (sparse_embeddings + dense_output)
        Concat with dense_output -> MLP backbone

    PLE (Progressive Layered Extraction) heads:
        Two shared experts + one task-specific expert per task.
        Gating network per task chooses how to mix shared + own.
        Three tasks: click (BCE), watch_seconds (regression on log1p),
                     like (BCE).

    Position-bias tower (training-only):
        position -> tiny MLP -> scalar bias
        Added to click logit before BCE. Discarded at serving.
        This lets the main tower learn relevance-only signal.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseEmbedder(nn.Module):
    """One embedding table per sparse feature, all sharing dimension."""

    def __init__(self, n_features: int, n_buckets: int, embedding_dim: int):
        super().__init__()
        # Single big table for memory efficiency; bucketed inputs span the
        # full range. In production you'd shard per-feature for cache locality.
        self.embedding_dim = embedding_dim
        self.n_features = n_features
        self.table = nn.Embedding(n_buckets * n_features, embedding_dim)
        self.register_buffer(
            "feature_offsets",
            torch.arange(n_features, dtype=torch.long) * n_buckets,
        )
        self.n_buckets = n_buckets

    def forward(self, sparse_buckets: torch.Tensor) -> torch.Tensor:
        """sparse_buckets: (B, n_features) long tensor. Returns (B, n_features, D)."""
        offset_buckets = sparse_buckets + self.feature_offsets.unsqueeze(0)
        return self.table(offset_buckets)


class DLRMBackbone(nn.Module):
    """DLRM bottom + interaction + top MLP, returns a shared representation."""

    def __init__(
        self,
        n_sparse_features: int,
        n_buckets: int,
        embedding_dim: int,
        dense_dim: int,
        bottom_mlp_dims: list[int] = [128, 64],
        top_mlp_dims: list[int] = [256, 128],
    ):
        super().__init__()
        self.n_sparse = n_sparse_features
        self.embedding_dim = embedding_dim
        self.sparse = SparseEmbedder(n_sparse_features, n_buckets, embedding_dim)

        # Bottom MLP for dense features — projects to embedding_dim so it
        # can participate in the pairwise interaction with sparse embeddings
        bot = []
        prev = dense_dim
        for h in bottom_mlp_dims:
            bot += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        bot += [nn.Linear(prev, embedding_dim)]
        self.bottom_mlp = nn.Sequential(*bot)

        # After interaction we have:
        #   (n_sparse + 1) "vectors" each of dim embedding_dim
        # Pairwise interactions = upper triangle of (n+1)x(n+1) matrix
        n_vectors = n_sparse_features + 1
        n_interactions = n_vectors * (n_vectors - 1) // 2
        top_in = embedding_dim + n_interactions

        top = []
        prev = top_in
        for h in top_mlp_dims:
            top += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.top_mlp = nn.Sequential(*top)
        self.output_dim = top_mlp_dims[-1]

    def forward(self, sparse_buckets, dense_features):
        """
        sparse_buckets:  (B, n_sparse)        long
        dense_features:  (B, dense_dim)       float
        Returns: (B, top_mlp_dims[-1])
        """
        # (B, n_sparse, D)
        sparse_emb = self.sparse(sparse_buckets)
        # (B, D)
        dense_emb = self.bottom_mlp(dense_features)

        # Stack all vectors: (B, n_sparse + 1, D)
        all_vecs = torch.cat([sparse_emb, dense_emb.unsqueeze(1)], dim=1)

        # Pairwise interactions (upper triangle)
        # (B, n+1, n+1)
        inter = torch.bmm(all_vecs, all_vecs.transpose(1, 2))
        n = all_vecs.size(1)
        idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=all_vecs.device)
        # (B, n_interactions)
        interactions = inter[:, idx_i, idx_j]

        # Concat with dense path
        x = torch.cat([dense_emb, interactions], dim=-1)
        return self.top_mlp(x)


class PLEExpert(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


class PLE(nn.Module):
    """Single-layer PLE: shared experts + per-task experts + per-task gates.

    For an MVP we stick to one extraction layer. Production typically stacks
    2-3 layers; the mechanics are identical, just repeated.
    """

    def __init__(
        self,
        in_dim: int,
        n_tasks: int,
        n_shared_experts: int = 2,
        n_specific_experts: int = 1,
        expert_hidden: int = 64,
    ):
        super().__init__()
        self.n_tasks = n_tasks
        self.n_shared = n_shared_experts
        self.n_specific = n_specific_experts

        self.shared_experts = nn.ModuleList(
            [PLEExpert(in_dim, expert_hidden) for _ in range(n_shared_experts)]
        )
        self.task_experts = nn.ModuleList(
            [
                nn.ModuleList([PLEExpert(in_dim, expert_hidden) for _ in range(n_specific_experts)])
                for _ in range(n_tasks)
            ]
        )

        # Gates: each task gates over (shared + its own specific) experts
        n_inputs_per_task = n_shared_experts + n_specific_experts
        self.gates = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(in_dim, n_inputs_per_task), nn.Softmax(dim=-1))
                for _ in range(n_tasks)
            ]
        )
        self.expert_hidden = expert_hidden

    def forward(self, x):
        """x: (B, in_dim). Returns list of (B, expert_hidden), one per task."""
        shared_out = [e(x) for e in self.shared_experts]   # list of (B, H)
        outs = []
        for t in range(self.n_tasks):
            specific_out = [e(x) for e in self.task_experts[t]]
            candidates = torch.stack(shared_out + specific_out, dim=1)  # (B, K, H)
            gate = self.gates[t](x).unsqueeze(-1)                       # (B, K, 1)
            out = (candidates * gate).sum(dim=1)                        # (B, H)
            outs.append(out)
        return outs


class L2Ranker(nn.Module):
    def __init__(
        self,
        n_sparse_features: int,
        n_buckets: int,
        dense_dim: int,
        embedding_dim: int = 32,
    ):
        super().__init__()
        self.backbone = DLRMBackbone(
            n_sparse_features=n_sparse_features,
            n_buckets=n_buckets,
            embedding_dim=embedding_dim,
            dense_dim=dense_dim,
        )
        self.ple = PLE(
            in_dim=self.backbone.output_dim,
            n_tasks=3,
            n_shared_experts=2,
            n_specific_experts=1,
            expert_hidden=64,
        )

        # Per-task heads
        self.click_head = nn.Linear(64, 1)
        self.watch_head = nn.Linear(64, 1)   # regression on log1p(watch_seconds)
        self.like_head = nn.Linear(64, 1)

        # Position-bias shallow tower (training only)
        self.position_bias_tower = nn.Sequential(
            nn.Embedding(20, 8),               # positions 0..19
            nn.Flatten(),
            nn.Linear(8, 1),
        )

    def forward(self, sparse_buckets, dense_features, position=None, training: bool = True):
        """
        Returns dict with keys: click_logit, watch_pred, like_logit.
        If training and position provided, position bias is added to click_logit.
        """
        rep = self.backbone(sparse_buckets, dense_features)
        task_outs = self.ple(rep)
        click_logit = self.click_head(task_outs[0]).squeeze(-1)
        watch_pred = self.watch_head(task_outs[1]).squeeze(-1)
        like_logit = self.like_head(task_outs[2]).squeeze(-1)

        if training and position is not None:
            pos_bias = self.position_bias_tower(position.clamp(0, 19)).squeeze(-1)
            click_logit = click_logit + pos_bias

        return {
            "click_logit": click_logit,
            "watch_pred": watch_pred,
            "like_logit": like_logit,
        }

    def serving_score(self, sparse_buckets, dense_features, weights=None):
        """At serving time we drop the position-bias term (it would be
        evaluated at the position the model is trying to predict — circular).

        Final score is a learned blend; here we use a fixed blend that
        matches the watch-time-as-primary-objective common in video recs.
        """
        if weights is None:
            weights = {"click": 0.3, "watch": 1.0, "like": 0.3}
        out = self.forward(sparse_buckets, dense_features, training=False)
        p_click = torch.sigmoid(out["click_logit"])
        # watch_pred is in log1p space — undo for blending
        e_watch = torch.expm1(out["watch_pred"]).clamp(min=0)
        p_like = torch.sigmoid(out["like_logit"])

        score = (
            weights["click"] * p_click
            + weights["watch"] * torch.log1p(e_watch) / 5.0  # normalize watch term
            + weights["like"] * p_like
        )
        return score, {"p_click": p_click, "e_watch": e_watch, "p_like": p_like}
