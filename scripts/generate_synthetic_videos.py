"""Generate synthetic video corpus — replaces YouTube hydration when no API key is available.

Produces 5000 videos with realistic-looking metadata and tag_vectors derived the
same way as hydrate_youtube_corpus.py (hash-based, 32-d). This gives the
interaction simulator a proper preference surface to score against.
"""
from __future__ import annotations
import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.clients import pg_cursor  # noqa: E402
from common.config import CFG  # noqa: E402

CHANNELS = [
    ("UCsBjURrPoezykLs9EqgamOA", "Fireship"),
    ("UCUyeluBRhGPCW4rPe_UvBZQ", "ThePrimeagen"),
    ("UC8butISFwT-Wl7EV0hUK0BQ", "freeCodeCamp"),
    ("UCWv7vMbMWH4-V0ZXdmDpPBA", "Programming with Mosh"),
    ("UC0e3QhIYukixgh5VVpKHH9Q", "Code Bullet"),
    ("UCXuqSBlHAE6Xw-yeJA0Tunw", "Linus Tech Tips"),
    ("UCO01ytfzgXYy4glnPJfEeMw", "GOTO Conferences"),
    ("UCYO_jab_esuFRV4b17AJtAw", "3Blue1Brown"),
    ("UCkw4JCwteGrDHIsyIIKo4tQ", "Welch Labs"),
    ("UCJbPGzawDH1njbqV-D5HqKw", "thenewboston"),
]

TAG_POOLS = {
    "programming": ["python", "javascript", "rust", "go", "c++", "java", "typescript",
                    "programming", "coding", "software"],
    "systems": ["linux", "operating systems", "networking", "database", "distributed systems",
                "kubernetes", "docker", "devops", "infrastructure", "cloud"],
    "ml": ["machine learning", "deep learning", "neural network", "pytorch", "tensorflow",
           "ai", "nlp", "computer vision", "llm", "data science"],
    "web_dev": ["react", "vue", "html", "css", "nodejs", "frontend", "backend", "api",
                "web development", "nextjs"],
    "algorithms": ["data structures", "algorithms", "leetcode", "dynamic programming",
                   "graphs", "sorting", "complexity", "competitive programming"],
    "math": ["mathematics", "linear algebra", "calculus", "statistics", "probability",
             "3blue1brown", "visualization", "proof"],
    "hardware": ["cpu", "gpu", "hardware", "electronics", "raspberry pi", "arduino",
                 "embedded", "fpga"],
    "career": ["career", "interview", "software engineer", "tech job", "salary",
               "productivity", "learning"],
}

CATEGORIES = ["28", "27", "26", "24", "22"]  # Science, Education, Howto, Entertainment, People


def derive_tag_vector(tags: list[str], category: str | None) -> list[float]:
    vec = np.zeros(CFG.tag_vector_dim, dtype=np.float32)
    for t in tags:
        idx = hash(t.lower()) % CFG.tag_vector_dim
        vec[idx] += 1.0
    if category:
        idx = hash(f"cat:{category.lower()}") % CFG.tag_vector_dim
        vec[idx] += 2.0
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    return vec.tolist()


def generate_video(rng: random.Random, i: int) -> tuple:
    video_id = f"synth_{i:05d}"
    channel_id, channel_title = rng.choice(CHANNELS)

    # Each video has a primary topic and 1-2 secondary topics
    topics = list(TAG_POOLS.keys())
    primary = rng.choice(topics)
    secondaries = rng.sample([t for t in topics if t != primary], k=rng.randint(0, 2))

    tags: list[str] = []
    tags += rng.sample(TAG_POOLS[primary], k=min(5, len(TAG_POOLS[primary])))
    for sec in secondaries:
        tags += rng.sample(TAG_POOLS[sec], k=min(2, len(TAG_POOLS[sec])))

    title_templates = [
        f"How to {tags[0].title()} in {rng.randint(10, 60)} minutes",
        f"{tags[0].title()} crash course for beginners",
        f"Why {tags[0].title()} is the future",
        f"Building a {tags[0].title()} project from scratch",
        f"{primary.replace('_', ' ').title()}: {tags[0].title()} explained",
        f"I spent {rng.randint(1, 100)} hours learning {tags[0].title()}",
        f"The ultimate {tags[0].title()} tutorial",
        f"{tags[0].title()} vs {tags[1].title() if len(tags) > 1 else 'everything else'}",
    ]
    title = rng.choice(title_templates)

    category = rng.choice(CATEGORIES)
    duration_sec = rng.randint(120, 7200)
    days_ago = rng.randint(0, 365 * 5)
    published_at = datetime.utcnow() - timedelta(days=days_ago)
    view_count = int(rng.lognormvariate(10, 2.5))
    like_count = int(view_count * rng.uniform(0.01, 0.08))

    tag_vec = derive_tag_vector(tags, category)

    return (
        video_id, title, f"A video about {', '.join(tags[:3])}.",
        channel_id, channel_title, duration_sec, published_at,
        view_count, like_count, tags, category, tag_vec,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-videos", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [generate_video(rng, i) for i in range(args.n_videos)]

    with pg_cursor() as cur:
        from psycopg2.extras import execute_values
        execute_values(
            cur,
            """
            INSERT INTO videos
                (video_id, title, description, channel_id, channel_title,
                 duration_sec, published_at, view_count, like_count,
                 tags, category, tag_vector)
            VALUES %s
            ON CONFLICT (video_id) DO UPDATE SET
                view_count = EXCLUDED.view_count,
                like_count = EXCLUDED.like_count
            """,
            rows,
        )

    print(f"Inserted {len(rows)} synthetic videos")


if __name__ == "__main__":
    main()
