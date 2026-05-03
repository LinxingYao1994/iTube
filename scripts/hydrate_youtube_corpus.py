"""One-time corpus hydration from YouTube Data API v3.

Quota math (default 10K units/day):
  - For each channel: channels.list to get uploads playlist ID  (1 unit)
  - playlistItems.list to walk uploads, paginated 50 at a time  (1 unit per page)
  - videos.list batched 50 at a time for full metadata          (1 unit per batch)

For 10 seed channels, ~500 videos each = 5K total:
  - 10 channels.list                 = 10 units
  - 100 playlistItems.list pages     = 100 units
  - 100 videos.list batches          = 100 units
  - Total                            = 210 units (out of 10K)

Run once. Re-runs are idempotent (UPSERT on video_id).

Usage:
  export YOUTUBE_API_KEY=...
  python scripts/hydrate_youtube_corpus.py \\
      --channel-ids configs/seed_channels.txt \\
      --max-per-channel 500
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

# Make `common` importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.clients import pg_cursor  # noqa: E402
from common.config import CFG  # noqa: E402

API_BASE = "https://www.googleapis.com/youtube/v3"


def _api_key() -> str:
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit(
            "YOUTUBE_API_KEY env var required. Get one at https://console.cloud.google.com/"
        )
    return key


def get_uploads_playlist_id(channel_id: str) -> str | None:
    r = requests.get(
        f"{API_BASE}/channels",
        params={"part": "contentDetails", "id": channel_id, "key": _api_key()},
        timeout=10,
    )
    r.raise_for_status()
    items = r.json().get("items", [])
    if not items:
        return None
    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]


def walk_uploads_playlist(playlist_id: str, max_videos: int) -> list[str]:
    """Return up to max_videos video IDs from a uploads playlist."""
    video_ids: list[str] = []
    page_token: str | None = None
    while len(video_ids) < max_videos:
        params = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": 50,
            "key": _api_key(),
        }
        if page_token:
            params["pageToken"] = page_token
        r = requests.get(f"{API_BASE}/playlistItems", params=params, timeout=10)
        r.raise_for_status()
        body = r.json()
        for it in body.get("items", []):
            video_ids.append(it["contentDetails"]["videoId"])
            if len(video_ids) >= max_videos:
                break
        page_token = body.get("nextPageToken")
        if not page_token:
            break
    return video_ids


def fetch_video_metadata(video_ids: list[str]) -> list[dict]:
    """Batch fetch metadata. videos.list accepts up to 50 IDs per call."""
    out: list[dict] = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        r = requests.get(
            f"{API_BASE}/videos",
            params={
                "part": "snippet,contentDetails,statistics",
                "id": ",".join(batch),
                "key": _api_key(),
            },
            timeout=10,
        )
        r.raise_for_status()
        out.extend(r.json().get("items", []))
        time.sleep(0.1)  # gentle rate limiting
    return out


def parse_iso8601_duration(s: str) -> int:
    """Parse ISO 8601 duration like 'PT15M33S' -> seconds. Best-effort."""
    if not s or not s.startswith("PT"):
        return 0
    s = s[2:]
    sec = 0
    num = ""
    for ch in s:
        if ch.isdigit():
            num += ch
        elif ch == "H":
            sec += int(num or 0) * 3600
            num = ""
        elif ch == "M":
            sec += int(num or 0) * 60
            num = ""
        elif ch == "S":
            sec += int(num or 0)
            num = ""
    return sec


def derive_tag_vector(tags: list[str], category: str | None) -> list[float]:
    """Map tags to a 32-d vector via hashing.

    This is a stand-in for real content embeddings. It gives the model some
    side-info beyond raw IDs and gives the simulator a reasonable preference
    surface to score against.
    """
    vec = np.zeros(CFG.tag_vector_dim, dtype=np.float32)
    for t in tags or []:
        idx = hash(t.lower()) % CFG.tag_vector_dim
        vec[idx] += 1.0
    if category:
        idx = hash(f"cat:{category.lower()}") % CFG.tag_vector_dim
        vec[idx] += 2.0  # category gets more weight
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    return vec.tolist()


def upsert_video(item: dict) -> None:
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    cd = item.get("contentDetails", {})
    tags = snippet.get("tags", []) or []
    category = snippet.get("categoryId")
    tag_vec = derive_tag_vector(tags, category)

    with pg_cursor() as cur:
        cur.execute(
            """
            INSERT INTO videos (video_id, title, description, channel_id, channel_title,
                                duration_sec, published_at, view_count, like_count,
                                tags, category, tag_vector)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (video_id) DO UPDATE SET
                title = EXCLUDED.title,
                view_count = EXCLUDED.view_count,
                like_count = EXCLUDED.like_count
            """,
            (
                item["id"],
                snippet.get("title", ""),
                snippet.get("description", ""),
                snippet.get("channelId", ""),
                snippet.get("channelTitle", ""),
                parse_iso8601_duration(cd.get("duration", "")),
                snippet.get("publishedAt"),
                int(stats.get("viewCount", 0) or 0),
                int(stats.get("likeCount", 0) or 0),
                tags,
                category,
                tag_vec,
            ),
        )


def read_channel_ids(path: str) -> list[str]:
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line.split()[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel-ids", required=True, help="File of channel IDs, one per line")
    ap.add_argument("--max-per-channel", type=int, default=500)
    args = ap.parse_args()

    channels = read_channel_ids(args.channel_ids)
    print(f"Hydrating {len(channels)} channels, max {args.max_per_channel} videos each")

    total = 0
    for ch in channels:
        try:
            up_id = get_uploads_playlist_id(ch)
            if not up_id:
                print(f"  [skip] {ch}: no uploads playlist")
                continue
            vids = walk_uploads_playlist(up_id, args.max_per_channel)
            print(f"  {ch}: {len(vids)} video IDs")
            meta = fetch_video_metadata(vids)
            for m in meta:
                upsert_video(m)
            total += len(meta)
        except requests.HTTPError as e:
            print(f"  [error] {ch}: {e}")
            if e.response is not None and e.response.status_code == 403:
                print("  Quota exceeded or auth failure — stopping.")
                break

    print(f"Done. {total} videos hydrated.")


if __name__ == "__main__":
    main()
