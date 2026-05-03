"""Generate synthetic users with latent preference vectors.

Each user gets a 32-d latent preference vector that lives in the same space
as the video tag_vectors. P(click) at training time will be a function of
their dot product. The recsys never sees this vector — it has to learn it
from interactions.
"""
from __future__ import annotations
import argparse
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.clients import pg_cursor  # noqa
from common.config import CFG  # noqa


COUNTRIES = ["US", "GB", "IN", "DE", "BR", "JP", "CA", "FR", "AU", "MX"]


def sample_latent_pref(rng: np.random.Generator, n_modes: int = 3) -> np.ndarray:
    """A user has 1-3 strong preference 'modes' over the tag space.

    Modeled as a mixture of sparse Gaussians. This produces users with clear
    interests (e.g. 'mostly ML, some systems') rather than uniform noise,
    which makes the recsys problem non-trivial but learnable.
    """
    n_modes = rng.integers(1, n_modes + 1)
    vec = np.zeros(CFG.tag_vector_dim, dtype=np.float32)
    for _ in range(int(n_modes)):
        mode_idx = rng.integers(0, CFG.tag_vector_dim)
        weight = rng.uniform(0.5, 1.5)
        vec[mode_idx] += weight
        # leak a little to nearby dims
        for jitter in (-1, 1):
            j = (mode_idx + jitter) % CFG.tag_vector_dim
            vec[j] += weight * 0.3
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    return vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-users", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rng_py = random.Random(args.seed)

    rows = []
    today = date.today()
    for i in range(args.n_users):
        user_id = f"u_{i:06d}"
        age_bucket = rng_py.randint(0, 6)
        country = rng_py.choice(COUNTRIES)
        signup = today - timedelta(days=rng_py.randint(0, 365 * 3))
        pref = sample_latent_pref(rng).tolist()
        rows.append((user_id, age_bucket, country, signup, pref))

    with pg_cursor() as cur:
        cur.executemany(
            """
            INSERT INTO users (user_id, age_bucket, country, signup_date, latent_pref)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (user_id) DO UPDATE SET latent_pref = EXCLUDED.latent_pref
            """,
            rows,
        )

    print(f"Inserted {len(rows)} synthetic users")


if __name__ == "__main__":
    main()
