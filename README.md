# iTube — AI-Driven Video Recommendation Engine

A runnable end-to-end video recommendation system. Multi-stage ranking pipeline
(two-tower retrieval → L1 distilled MLP → L2 DLRM+PLE), real YouTube corpus,
synthetic interaction simulation, and a React frontend with YouTube iframe player.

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
                                                                        │
                                                          [ Serving API → Frontend ]
                                                                        │
 user clicks/watches  ◄── YouTube iframe player ◄───────── React UI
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
# from the project root:
cd notebooks
MODEL_DIR=../data/models DATA_DIR=../data \
    jupyter nbconvert --to notebook --execute --inplace 01_validation.ipynb
```

Or open the notebook interactively with `jupyter lab`. The notebook reports:
- Retrieval recall@K vs ground-truth preference ranking
- L2 click-prediction AUC on held-out impressions
- Spearman correlation between L1 and L2 scores (distillation quality)
- Top-20 vs random preference-score lift (end-to-end sanity check)

### 7. Start the full stack

```bash
docker compose up -d serving retrieval l1 l2 event_collector frontend
```

Wait ~10 seconds for the model services to load weights, then open:

**http://localhost:3000**

Type a user ID (e.g. `u_000042`), click **fetch recommendations**, and click any
result to play it. Watch heartbeats fire every 10 s while the player is in a playing
state and are posted to the event collector.

### 8. (Optional) Flink streaming layer

For real-time feature aggregation (5-min CTR, session click counts → Redis):

```bash
# Production-shaped Flink job:
docker compose up -d jobmanager taskmanager
docker compose exec jobmanager flink run -py /opt/flink/usrlib/feature_aggregation.py

# Lightweight Python equivalent (same logic, no JVM):
python services/flink_jobs/feature_aggregator_py.py
```

---

## Service map

| Service | Port | Description |
|---|---|---|
| postgres | 5432 | Videos, users, interactions |
| redis | 6379 | Tier-1 real-time features |
| kafka | 9092 | Event stream (impressions, clicks, watches) |
| retrieval | 8001 | Two-tower + FAISS, returns top-1000 |
| l1 | 8002 | Distilled MLP, cuts 1000 → 200 |
| l2 | 8003 | DLRM+PLE, cuts 200 → 20 with per-task scores |
| serving | 8000 | Orchestrator: retrieval → L1 → L2, emits Kafka events |
| event_collector | 8010 | Receives frontend click/watch events |
| frontend | 3000 | React UI with YouTube iframe player |

---

## Re-running with a fresh YouTube corpus

If you want to swap in new channels or re-hydrate after the initial run:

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

# 5. Restart model services to load new weights
docker compose restart retrieval l1 l2 serving
```

---

## Architecture notes

**Two-tower with log-Q correction.** In-batch negatives oversample popular items.
Subtracting `log(sampling_prob)` from logits along the item axis cancels this bias
(YouTube two-tower paper).

**FAISS `IndexFlatIP` over IVF-PQ.** 5K vectors × 64-d is sub-millisecond on flat
search. IVF-PQ would add a training step with no latency benefit at this scale.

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

- No tests (pytest stubs are the obvious next step)
- Single-machine only — real stacks shard FAISS and run many L2 replicas
- Interactions are synthetic — plug in real session logs via the same schema
- Cold-start falls through to near-random retrieval for unseen user IDs
- Position-bias tower is trained on synthetic curves, not logged serving positions
