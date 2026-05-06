# iTube — AI-Driven Video Recommendation Engine

A runnable end-to-end video recommendation system. Multi-stage ranking pipeline
(two-tower retrieval → L1 distilled MLP → L2 DLRM+PLE), real YouTube corpus,
synthetic interaction simulation, real-time feature store, and a React frontend
with YouTube iframe player.

```
[ YouTube Data API ]  ──► one-time corpus hydration
                                    │
                                    ▼
                        ┌─────────────────────┐
                        │  Postgres: videos,  │
                        │  users, interactions │
                        └──────────┬──────────┘
                                   │
                        ┌──────────┴──────────┐
                        │                     │
            [ Two-Tower training ]   [ DLRM + PLE training ]
                        │                     │
                        ▼                     ▼
                [ FAISS index ]      [ TorchScript models ]
                        │                     │
 user_id ──► [ Retrieval ] ──► 1000 ──► [ L1 ] ──► 200 ──► [ L2 ] ──► 20
              ▲ session blend                                             │
              │                                         [ Serving API → Frontend ]
    Redis tier-1 ◄── [ Feature Aggregator ] ◄── Kafka ◄── user clicks/watches
```

---

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Docker Desktop | latest | includes `docker compose` |
| Python | 3.11+ | for training scripts |
| YouTube Data API v3 key | — | free, ~210 quota units for 5K videos |

Get a YouTube API key: [console.cloud.google.com](https://console.cloud.google.com) → APIs & Services → Library → YouTube Data API v3 → Enable → Credentials → Create API Key.

---

## Quick start

### 1. Clone and install Python dependencies

```bash
git clone https://github.com/LinxingYao1994/iTube.git
cd iTube
pip install -r requirements.txt
```

### 2. Start infrastructure

```bash
docker compose up -d postgres redis kafka zookeeper
```

Wait ~10 seconds for Postgres to finish initializing (it runs `infra/init.sql` on first boot).

### 3. Hydrate the video corpus

```bash
export YOUTUBE_API_KEY=<your-key>

python scripts/hydrate_youtube_corpus.py \
    --channel-ids configs/seed_channels.txt \
    --max-per-channel 500
```

This fetches metadata for up to 5 000 videos across the seed channels and writes
them to Postgres. Re-runs are safe (UPSERT). Quota cost: ~210 of the 10K daily default.

**Want different channels?** Edit `configs/seed_channels.txt` — one YouTube channel
ID (`UC…`) per line. To find a channel ID: view the channel page source and search for
`"channelId":"UC…"`.

**No API key?** Run the synthetic fallback instead — generates 5 000 fake videos with
realistic tag vectors so the rest of the pipeline works without any quota cost:

```bash
python scripts/generate_synthetic_videos.py --n-videos 5000
```

### 4. Generate synthetic users and interactions

```bash
python scripts/generate_synthetic_users.py --n-users 1000
python scripts/simulate_interactions.py --n-events 500000
```

Each user gets a latent 32-d preference vector. The simulator samples clicks via
`P(click) = sigmoid(user_pref · video_tag_vector + popularity - position_penalty + noise)`.
Watch-time and likes are conditioned on click. This gives a known ground-truth
preference structure the model has to recover — useful for offline evaluation.

### 5. Train all three stages

Run in order — L1 depends on L2 weights:

```bash
python services/training/train_two_tower.py
python services/training/train_l2_dlrm_ple.py
python services/training/train_l1_distill.py
```

Outputs land in `data/models/`:

| File | What it is |
|---|---|
| `two_tower.pt` | User + item tower weights |
| `faiss.index` | Flat IP index over 64-d item embeddings |
| `video_id_lookup.npy` | FAISS position → video_id mapping |
| `l2_dlrm_ple.pt` | DLRM backbone + PLE multi-task head |
| `l1_ranker.pt` | Distilled lightweight MLP |

Training time on CPU: ~5 min total for 5 epochs each on 500K interactions.

### 6. Validate offline (optional)

```bash
cd notebooks
MODEL_DIR=../data/models DATA_DIR=../data \
    jupyter nbconvert --to notebook --execute --inplace 01_validation.ipynb
```

Or open interactively with `jupyter lab`. The notebook reports retrieval recall@K,
L2 click-AUC, L1↔L2 Spearman correlation, and end-to-end preference-score lift.

### 7. Start the full stack

```bash
docker compose up -d serving retrieval l1 l2 event_collector feature_aggregator frontend
```

Wait ~10 seconds for model services to load weights, then open **http://localhost:3000**.

### 8. Use it

- Click **Generate** to pick a random user and load their personalised recommendations.
- Type any `user_id` (e.g. `u_000042`) in the input and press **Enter** to load a specific user.
- Scroll down — the grid reveals 20 more videos per scroll step (80 fetched upfront).
- Click any video card to enter the watch view. The YouTube iframe autoplays.
- The right sidebar shows the full candidate list; click any entry to switch videos.
- Click the **iTube** logo to return to the home grid. Recommendations refresh automatically, incorporating any watches from your session.

---

## Service map

| Service | Port | Description |
|---|---|---|
| postgres | 5432 | Videos, users, interactions |
| redis | 6379 | Tier-1 real-time features (recent watches, session CTR, tag affinity) |
| kafka | 9092 | Event stream (impressions, clicks, watches) |
| retrieval | 8001 | Two-tower + FAISS + session-embedding blend |
| l1 | 8002 | Distilled MLP, cuts 1000 → 200 |
| l2 | 8003 | DLRM+PLE, cuts 200 → 20 with per-task scores |
| serving | 8000 | Orchestrator: retrieval → L1 → L2 → metadata hydration |
| event_collector | 8010 | Receives frontend events; writes to Kafka and Redis immediately |
| feature_aggregator | — | Consumes Kafka; computes 5-min CTR and tag-affinity vectors → Redis |
| frontend | 3000 | React UI — home grid, YouTube iframe player, infinite scroll |

---

## Real-time feature loop

Every click and watch event flows through a three-tier pipeline so the next
recommendation request already reflects what the user just did:

```
User clicks video
      │
      ├──► event_collector writes to Redis immediately (<1 ms)
      │      user:{uid}:recent_watches  (LPUSH, LTRIM to 20)
      │      user:{uid}:session_clicks  (INCR, 30-min TTL)
      │
      └──► Kafka topic rec.clicks
                │
                ▼
      feature_aggregator (Python consumer, always running)
        · 5-min sliding CTR  ──► Redis  user:{uid}:ctr_5min
        · EMA of tag_vectors ──► Redis  user:{uid}:tag_affinity

On next recommendation request:
  retrieval  reads recent_watches → reconstructs FAISS embeddings of
             last 10 watched videos → blends with user-tower query:
             q = (1-α)·tower_query + α·mean(session_embeddings)
             (α ramps 0 → 0.35 as history grows)

  serving    reads ctr_5min + session_clicks from Redis
             forwards both to L1 and L2 as live dense features
```

---

## Re-running with a fresh YouTube corpus

```bash
# 1. Clear old videos and interactions (keeps users)
docker exec <postgres-container> psql -U vidrec -d vidrec \
    -c "TRUNCATE interactions; TRUNCATE videos;"

# 2. Hydrate new corpus
export YOUTUBE_API_KEY=<your-key>
python scripts/hydrate_youtube_corpus.py \
    --channel-ids configs/seed_channels.txt \
    --max-per-channel 500

# 3. Re-simulate
python scripts/simulate_interactions.py --n-events 500000

# 4. Retrain
python services/training/train_two_tower.py
python services/training/train_l2_dlrm_ple.py
python services/training/train_l1_distill.py

# 5. Restart model services to pick up new weights
docker compose restart retrieval l1 l2 serving
```

---

## Architecture notes

**Two-tower with log-Q correction.** In-batch negatives oversample popular items.
Subtracting `log(sampling_prob)` from logits along the item axis cancels this bias
(YouTube two-tower paper).

**FAISS `IndexFlatIP` over IVF-PQ.** 5K vectors × 64-d is sub-millisecond on flat
search. IVF-PQ would add a training step with no latency benefit at this scale.

**Session-embedding blend at retrieval time.** After the user tower produces a 64-d
query, the retrieval service reconstructs FAISS embeddings for the user's last 10
watched videos and blends them in: `q = normalise((1-α)·tower + α·mean(session_embs))`.
This shifts results toward the current session's topic without retraining.

**L1 distillation.** L1 scores ~1 000 candidates in <5 ms. Trained with KL divergence
against L2's soft click probabilities plus a small BCE auxiliary on hard labels.

**Position-bias tower (training only).** A shallow position → scalar bias is added to
the click logit at training time and dropped at serving. This lets the main tower learn
relevance rather than position.

**PLE multi-task head.** Three tasks (click, watch-time, like) share two experts and
each has one task-specific expert. Gates per task mix shared and specific outputs.

**Watch regression in log1p space.** Watch seconds is heavy-tailed. Predict
`log1p(watch_seconds)` with MSE, then `expm1` at serving. Loss applied on clicked
rows only.

**Deterministic A/B bucketing.** `md5(experiment_id + user_id) % total_weight`.
Per-call decisions cause arm flapping; deterministic hashing keeps a user in the same
arm for the experiment lifetime.

---

## What is not production-ready

- No tests — pytest stubs for model classes and the bucketing logic are the obvious next step
- Single-machine only — real stacks shard FAISS and run many L2 replicas
- Interactions are synthetic — plug in real session logs via the same schema
- Cold-start falls through to near-random retrieval for unseen user IDs
- Position-bias tower trained on synthetic curves, not logged serving positions
- L1/L2 were trained with `ctr_5min = 0`; a retrain after the feature aggregator has
  run for a while will let them fully learn from the live CTR signal
