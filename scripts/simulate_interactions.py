"""Generate synthetic impressions, clicks, watches, and likes.

Ground-truth model:
    score = user.latent_pref · video.tag_vector + popularity_bias + noise
    p_click_given_impression = sigmoid(score - position_penalty(rank))
    watch_seconds | click ~ duration * sigmoid(score) * Beta(2, 1)
    p_like | click = sigmoid(score - 1.0)

Position bias is baked in deliberately so that L2 has something to debias.
The L2 trainer's position-bias tower should learn to attribute part of the
click signal to position rather than relevance.

This generates a session-style log: per session, the user is shown ~10
videos sampled from a candidate pool that's a mix of (a) videos relevant
to their latent pref and (b) random videos. This mimics what a real
retrieval system would produce.
"""
from __future__ import annotations
import argparse
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.clients import pg_cursor  # noqa


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def position_penalty(rank: int) -> float:
    """Strong bias toward position 1, decaying. Matches typical real curves."""
    return 0.8 * np.log1p(rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-events", type=int, default=500_000,
                    help="Approximate target. Actual count varies with click-through.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--session-size", type=int, default=10)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # Load users + videos into memory. 5K videos × 1K users is small.
    with pg_cursor(dict_rows=True) as cur:
        cur.execute("SELECT user_id, latent_pref FROM users")
        users = cur.fetchall()
        cur.execute(
            "SELECT video_id, tag_vector, view_count, duration_sec "
            "FROM videos WHERE tag_vector IS NOT NULL"
        )
        videos = cur.fetchall()

    if not users or not videos:
        raise SystemExit("Need users and videos before simulating. Run hydrate + generate_synthetic_users first.")

    print(f"Simulating from {len(users)} users x {len(videos)} videos")

    user_prefs = np.array([u["latent_pref"] for u in users], dtype=np.float32)
    user_ids = [u["user_id"] for u in users]
    video_tags = np.array([v["tag_vector"] for v in videos], dtype=np.float32)
    video_ids = [v["video_id"] for v in videos]
    durations = np.array([v["duration_sec"] or 600 for v in videos], dtype=np.float32)
    view_counts = np.array([max(v["view_count"], 1) for v in videos], dtype=np.float32)
    pop_log = np.log(view_counts) / np.log(view_counts).max()  # 0..1

    n_videos = len(videos)
    base_ts = datetime.utcnow() - timedelta(days=30)

    impressions = []
    clicks = []
    watches = []
    likes = []

    n_sessions_target = args.n_events // args.session_size
    print(f"Targeting {n_sessions_target} sessions of {args.session_size} impressions each")

    for sess in range(n_sessions_target):
        u_idx = rng.integers(0, len(users))
        user_id = user_ids[u_idx]
        pref = user_prefs[u_idx]

        # Build a candidate pool: 70% biased toward user's preferences,
        # 30% random. This roughly mimics what retrieval would surface.
        relevance_logits = video_tags @ pref + 0.3 * pop_log
        top_k = np.argpartition(-relevance_logits, 100)[:100]
        relevant_pool = top_k
        random_pool = rng.integers(0, n_videos, size=50)
        pool = np.concatenate([relevant_pool, random_pool])

        # Sample without replacement for the session
        chosen = rng.choice(pool, size=min(args.session_size, len(pool)), replace=False)

        request_id = str(uuid.uuid4())
        sess_ts = base_ts + timedelta(minutes=sess * 0.1)
        arm = "control" if rng.random() < 0.5 else "treatment"

        for rank, v_idx in enumerate(chosen):
            video_id = video_ids[v_idx]
            score = float(video_tags[v_idx] @ pref) + 0.2 * float(pop_log[v_idx])
            score += float(rng.normal(0, 0.3))

            impressions.append((user_id, video_id, request_id, "impression",
                                rank, None, arm, sess_ts))

            # Click model with position bias
            p_click = sigmoid(score - position_penalty(rank))
            if rng.random() < p_click:
                click_ts = sess_ts + timedelta(seconds=rank * 2)
                clicks.append((user_id, video_id, request_id, "click",
                               rank, None, arm, click_ts))

                # Watch time conditioned on click
                watch_pct = sigmoid(score) * float(rng.beta(2, 1))
                watch_sec = float(durations[v_idx]) * watch_pct
                watch_ts = click_ts + timedelta(seconds=2)
                watches.append((user_id, video_id, request_id, "watch",
                                rank, watch_sec, arm, watch_ts))

                # Like
                p_like = sigmoid(score - 1.0)
                if rng.random() < p_like:
                    like_ts = watch_ts + timedelta(seconds=watch_sec * 0.5)
                    likes.append((user_id, video_id, request_id, "like",
                                  rank, None, arm, like_ts))

        if (sess + 1) % 5000 == 0:
            print(f"  {sess + 1}/{n_sessions_target} sessions; "
                  f"impressions={len(impressions)} clicks={len(clicks)} watches={len(watches)}")

    all_events = impressions + clicks + watches + likes
    print(f"Total events: {len(all_events)}  "
          f"(impr={len(impressions)}, click={len(clicks)}, watch={len(watches)}, like={len(likes)})")

    # Bulk insert
    with pg_cursor() as cur:
        psycopg_extras_executemany(cur, all_events, batch_size=10_000)

    print("Done.")


def psycopg_extras_executemany(cur, rows, batch_size=10_000):
    """Plain executemany would be slow at this scale; use execute_values."""
    from psycopg2.extras import execute_values
    sql = """
        INSERT INTO interactions
            (user_id, video_id, request_id, event_type, position, watch_seconds, experiment_arm, ts)
        VALUES %s
    """
    for i in range(0, len(rows), batch_size):
        execute_values(cur, sql, rows[i:i + batch_size])


if __name__ == "__main__":
    main()
