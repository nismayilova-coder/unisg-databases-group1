# Storage & Indexing on distinct real-text profiles (3k and 100k)

*Storage & Indexing team. Robustness check for the main benchmark
(`reports/storage_indexing_benchmark.md` on the `Yijun` branch): the same
designs and indexes, run on 100,000 profiles that are all different texts.
Postgres 18 + pgvector 0.8.6 in Docker (8 GB RAM, `shared_buffers` 2 GB) on a
MacBook. Scripts: `05_build_benchmark_data.py`, `06_benchmark.py`,
`07_build_profiles.py`, `08_embed_profiles.py`. Raw results:
`results/benchmark_3k.csv`, `results/benchmark_100k.csv`, `results/plans/`.*

## Why a second dataset

The main benchmark scales past 3,000 rows with profiles from our own template
generator (`01_generate_profiles.py`). Templates repeat: some bios are
identical, so even an exact search only reaches 0.97-0.995 recall@10 (ties are
broken arbitrarily), and near-identical vectors make the nearest-neighbour
problem easier than it is with real text. An earlier version of our benchmark,
which scaled up by copying the 3,000 profiles with noise, showed the same
effect even more strongly: recall was 0.98-1.0 for every index setting, so
there was no speed/accuracy trade-off to measure.

To check that our recommendation does not depend on this, we reran the
benchmark on profiles where every bio is a different text.

## Data

- **Source:** [nvidia/Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA)
  (CC-BY-4.0): 1,000,000 synthetic personas, each written separately by an
  LLM, with census-shaped demographics. Synthetic, but no two bios are the same.
- **Mapped onto our profile shape** (`07_build_profiles.py`): name, `about`
  (professional bio, ~330 chars), `details` (skills, background and hobby
  paragraphs, ~2,000 chars), `field` (occupation), `skills` (text[]),
  degree level, age, gender, state, city, career goal.
- **Embedding:** all-MiniLM-L6-v2 (384-dim, cosine) of field + skills + bio,
  the same model as the rest of the project (`08_embed_profiles.py`).
- **Sizes:** 3k and 100k are the first N rows of a seeded shuffle, i.e.
  random samples of the same dataset, so only the row count changes.
- **Spread check:** on 3,000-bio samples, the average similarity to each
  profile's nearest neighbour is 0.61 for Nemotron vs 0.77 for our enriched
  student profiles, and there are no near-duplicate pairs (> 0.9). The vectors
  are more spread out than our own data, i.e. a harder, more realistic test
  for approximate indexes.
- **Row width:** an inline row averages 4.9 KB (1.5 KB vector + ~2 KB
  `details` + bio), well past Postgres's ~2 KB TOAST threshold. Our template
  profiles are short, so their rows were dominated by the vector.

## Method

Same as the main benchmark: inline table vs separate `user_embeddings` table;
no index / HNSW (`m=16, ef_construction=64`) / IVFFlat (`lists = rows/1000`).
Each index is swept over its search knob (`hnsw.ef_search`, `ivfflat.probes`)
without rebuilding.

- **Queries:** 50 = 15 natural-language queries from `04_evaluate.py` + 35
  "people similar to this profile" queries (a random profile's vector with a
  little noise). One warm-up pass, then one timed pass.
- **Recall@10** against the exact top 10 from a full scan of the same table.
- **Latency** is measured from Python (round trip through psycopg2), so it
  includes ~1 ms of driver overhead the main benchmark (Postgres
  `Execution Time`) does not. Compare trends between the two reports, not
  absolute milliseconds.
- Every index row runs with `enable_seqscan = off`, so it measures the index;
  `planner_uses_index` records whether Postgres would have picked it by itself.

## Results

### 100k rows

| Index | Setting | Inline: recall / median | Separate: recall / median |
|---|---|---|---|
| none (exact) | - | 1.000 / 106.7 ms | 1.000 / 25.1 ms |
| HNSW | ef_search=10 | 0.838 / 1.4 ms | 0.808 / 1.7 ms |
| HNSW | ef_search=40 (default) | 0.940 / 1.9 ms | 0.932 / 2.2 ms |
| HNSW | **ef_search=100** | **0.972 / 2.9 ms** | **0.980 / 2.9 ms** |
| HNSW | ef_search=200 | 0.990 / 4.7 ms | 0.992 / 4.1 ms |
| HNSW | ef_search=400 | 0.998 / 7.0 ms | 1.000 / 6.6 ms |
| IVFFlat | probes=1 (default) | 0.770 / 1.5 ms | 0.736 / 2.0 ms |
| IVFFlat | probes=5 | 0.944 / 3.6 ms | 0.948 / 3.3 ms |
| IVFFlat | probes=10 | 0.978 / 6.5 ms | 0.984 / 5.9 ms |
| IVFFlat | probes=20 | 0.996 / 11.6 ms | 0.996 / 10.3 ms |
| IVFFlat | probes=50 | 1.000 / 24.7 ms | 1.000 / 24.5 ms |

| | Build | Index size |
|---|---|---|
| HNSW | 13.6-14.6 s | 195 MB |
| IVFFlat | 1.5-1.6 s | 157 MB |

Storage: inline 548 MB in total; separate 375 MB (`users`) + 159 MB
(`user_embeddings`).

### 3k rows

| Index | Setting | Inline: recall / median | Separate: recall / median |
|---|---|---|---|
| none (exact) | - | 1.000 / 7.1 ms | 1.000 / 1.9 ms |
| HNSW | ef_search=10 | 0.982 / 1.0 ms | 0.978 / 1.1 ms |
| HNSW | ef_search=40 (default) | 0.996 / 1.5 ms | 0.996 / 1.2 ms |
| IVFFlat | probes=1 (default) | 0.840 / 1.4 ms | 0.836 / 1.3 ms |
| IVFFlat | probes=2 | 0.962 / 2.0 ms | 0.960 / 1.7 ms |

HNSW: 0.8 s, 5.9 MB. IVFFlat: 0.1 s, 4.7 MB. At `ef_search >= 100` and
`probes >= 2` Postgres prefers a sequential scan at this size.

### Template data vs distinct data at 100k (recall@10)

| Index, setting | Template profiles (main benchmark) | Distinct profiles (this report) |
|---|---|---|
| Exact search | 0.995 (ties) | 1.000 |
| HNSW, ef_search=40 | 0.955-0.985 | 0.932-0.940 |
| HNSW, ef_search=100 | 0.995 | 0.972-0.980 |
| IVFFlat, probes=1 | 0.760-0.785 | 0.736-0.770 |
| IVFFlat, probes=10 | 0.945-0.960 | 0.978-0.984 |

Different query sets (20 vs 50 queries), so differences of 1-2 points are
within noise.

## Findings

1. **The recommendation holds on distinct data: separate table + HNSW.**
   HNSW is again faster than IVFFlat at every recall level (0.99 recall: 4-5 ms
   vs ~11 ms) and degrades gracefully at low settings, where IVFFlat drops to
   0.74.
2. **HNSW needs a slightly higher `ef_search` on distinct data.** With
   `ef_search=100`, recall is 0.97-0.98 here vs 0.995 on template data; 0.99
   needs `ef_search=200`. Template data makes HNSW look a little better than it
   is. For a matching product, `ef_search` 100-200 is the range to use.
3. **Without an index, the inline table is 4.3x slower, and TOAST is the
   reason.** With realistic, wide profiles the inline row (4.9 KB) does not fit
   on a page together with its vector, so Postgres moves the vector out of line
   into the TOAST table. Measured at 100k: the inline TOAST table is 387 MB vs
   218 MB for the profile table alone; the 169 MB difference is the 100k
   vectors (100k x 1.5 KB = 154 MB plus overhead). Every exact scan must fetch
   each vector back from TOAST: 107 ms vs 25 ms on the narrow
   `user_embeddings` table, whose vectors stay in the main table. On the short
   template bios the gap was only 1.3-1.4x at 100k and 1M, so the gap depends
   on how wide the profile is, and real profiles are wide.
4. **With an index, the design does not matter.** Inline and separate are
   within noise of each other for both HNSW and IVFFlat, because the index
   stores its own copy of each vector.
5. **The trade-off only appears with scale.** At 3k, HNSW is near-exact at
   every setting and an exact scan of the separate table takes 1.9 ms. An index
   is not worth its cost there. At 100k the exact scan takes 25 ms and recall
   becomes a real choice.

## Limitations

- 50 queries; 35 of them start from an existing profile's vector, which makes
  recall slightly optimistic. Small recall differences (< 0.02) between inline
  and separate are noise.
- One run on one laptop, warm cache, a single connection.
- Nemotron is US general-population data, not students. This does not change
  index behaviour, but it is not the Studyond population.
- 1M rows: the embedding and benchmark are running; results will be added as
  `results/benchmark_1m.csv`.

## Reproduce

```bash
python 07_build_profiles.py            # data/raw/nemotron/*.parquet -> data/profiles_1m.parquet
python 08_embed_profiles.py 100000     # first 100k embeddings (resumable)
python 05_build_benchmark_data.py 3k 100k
python 06_benchmark.py 3k 100k
```
