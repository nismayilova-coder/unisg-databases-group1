# Storage & Indexing on distinct real-text profiles (3k, 100k, 1M)

*Storage & Indexing team. Robustness check for the main benchmark
(`reports/storage_indexing_benchmark.md` on the `Yijun` branch): the same
designs and indexes, run on up to 1,000,000 profiles that are all different
texts, plus two experiments from Uber's OpenSearch case (index compression and
latency under concurrent load). Postgres 18 + pgvector 0.8.6 in Docker (8 GB
RAM, `shared_buffers` 2 GB, `maintenance_work_mem` 4 GB) on a MacBook.
Scripts: `05_build_benchmark_data.py`, `06_benchmark.py`,
`07_build_profiles.py`, `08_embed_profiles.py`, `09_halfvec_index.py`,
`10_load_test.py`, `11_inspect_matches.py`, `12_new_students.py`,
`13_hybrid_breakeven.py`. Raw results: `results/benchmark_{3k,100k,1m}.csv`,
`results/halfvec_100k.csv`, `results/load_100k.csv`,
`results/inspect_matches_1m.md`, `results/new_students_100k.csv`,
`results/hybrid_breakeven_100k.csv`, `results/plans/`.*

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
  the same model as the rest of the project (`08_embed_profiles.py`, ~150
  profiles/s on the laptop GPU, ~1.7 h for 1M).
- **Sizes:** 3k, 100k and 1M are the first N rows of a seeded shuffle, i.e.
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
  includes ~1-2 ms of driver overhead the main benchmark (Postgres
  `Execution Time`) does not. Compare trends between the two reports, not
  absolute milliseconds.
- Every index row runs with `enable_seqscan = off`, so it measures the index;
  `planner_uses_index` records whether Postgres would have picked it by itself.

## Results

### Scaling (separate design unless noted)

| Rows | Exact scan: separate / inline | HNSW ef_search=100: recall / median | IVFFlat probes=10: recall / median | HNSW build / size | IVFFlat build / size |
|---|---|---|---|---|---|
| 3k | 1.9 / 7.1 ms | 1.000 / 1.5 ms | (3 lists: 1.000) | 0.8 s / 6 MB | 0.1 s / 5 MB |
| 100k | 25 / 107 ms | 0.972-0.980 / 2.9 ms | 0.978-0.984 / 5.9-6.5 ms | 14 s / 195 MB | 1.5 s / 157 MB |
| 1M | 246 / 2,912 ms | 0.918-0.952 / 4.1-5.7 ms | 0.946-0.948 / 6.9-10.0 ms | 195-204 s / 1,953 MB | 60-72 s / 1,567 MB |

Ranges are inline vs separate. Both designs get their own index build, and
HNSW builds are not deterministic, so part of the inline/separate spread at
the same setting is build-to-build variation (about ±0.03 recall).

### 1M rows

| Index | Setting | Inline: recall / median | Separate: recall / median |
|---|---|---|---|
| none (exact) | - | 1.000 / 2,912 ms | 1.000 / 246 ms |
| HNSW | ef_search=10 | 0.782 / 2.3 ms | 0.734 / 2.3 ms |
| HNSW | ef_search=40 (default) | 0.874 / 3.6 ms | 0.866 / 3.7 ms |
| HNSW | ef_search=100 | 0.918 / 4.1 ms | 0.952 / 5.7 ms |
| HNSW | ef_search=200 | 0.946 / 6.5 ms | 0.960 / 8.3 ms |
| HNSW | ef_search=400 | 0.966 / 12.0 ms | 0.980 / 12.2 ms |
| IVFFlat | probes=1 (default) | 0.614 / 2.9 ms | 0.616 / 2.1 ms |
| IVFFlat | probes=5 | 0.892 / 5.8 ms | 0.878 / 4.4 ms |
| IVFFlat | probes=10 | 0.948 / 10.0 ms | 0.946 / 6.9 ms |
| IVFFlat | probes=20 | 0.972 / 17.8 ms | 0.974 / 12.5 ms |
| IVFFlat | probes=100 | 0.994 / 84.2 ms | 0.988 / 60.0 ms |

Storage at 1M: inline 5,477 MB in total (1,531 MB table + 3,870 MB TOAST);
separate 3,750 MB (`users`) + 1,592 MB (`user_embeddings`, no TOAST).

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

Storage at 100k: inline 548 MB in total; separate 375 MB (`users`) + 159 MB
(`user_embeddings`).

### 3k rows

| Index | Setting | Inline: recall / median | Separate: recall / median |
|---|---|---|---|
| none (exact) | - | 1.000 / 7.1 ms | 1.000 / 1.9 ms |
| HNSW | ef_search=10 | 0.982 / 1.0 ms | 0.978 / 1.1 ms |
| HNSW | ef_search=40 (default) | 0.996 / 1.5 ms | 0.996 / 1.2 ms |
| IVFFlat | probes=1 (default) | 0.840 / 1.4 ms | 0.836 / 1.3 ms |
| IVFFlat | probes=2 | 0.962 / 2.0 ms | 0.960 / 1.7 ms |

At `ef_search >= 100` and `probes >= 2` Postgres prefers a sequential scan at
this size.

### Template data vs distinct data (HNSW recall@10)

| Rows, setting | Template profiles (main benchmark) | Distinct profiles (this report) |
|---|---|---|
| 100k, exact search | 0.995 (ties) | 1.000 |
| 100k, ef_search=40 | 0.955-0.985 | 0.932-0.940 |
| 100k, ef_search=100 | 0.995 | 0.972-0.980 |
| 1M, ef_search=40 | 0.970 | 0.866-0.874 |
| 1M, ef_search=100 | 0.975 | 0.918-0.952 |
| 1M, ef_search=200 | 0.980 | 0.946-0.960 |

Different query sets (20 vs 50 queries), so differences of 1-2 points are
within noise; the 1M gap is far larger than that.

### Half-precision HNSW index (Uber: shrink the index), 100k, separate

`09_halfvec_index.py` indexes `embedding::halfvec(384)` (2 bytes per dimension)
while the table keeps full-precision vectors. Both indexes built in the same
run on a quiet machine:

| Index | Build | Size | ef_search=100: recall / median | ef_search=200: recall / median |
|---|---|---|---|---|
| float32 (`vector`) | 12.4 s | 195 MB | 0.978 / 2.7 ms | 0.990 / 4.1 ms |
| **float16 (`halfvec`)** | **8.9 s** | **112 MB (-43%)** | **0.972 / 2.4 ms** | **0.992 / 3.0 ms** |

### Concurrent load (Uber: p99 at a target QPS), 100k, separate

`10_load_test.py`: 1-16 clients (separate processes, one connection each)
query back to back for 15 s after a 3 s warm-up; 500 different query vectors.

| Clients | HNSW ef_search=100: queries/s | p50 / p95 / p99 | No index: queries/s | p50 / p95 / p99 |
|---|---|---|---|---|
| 1 | 355 | 2.7 / 4.2 / 5.1 ms | 48 | 19.9 / 21.3 / 46.7 ms |
| 2 | 696 | 2.8 / 4.4 / 5.3 ms | 78 | 25.6 / 29.0 / 31.6 ms |
| 4 | 1,499 | 2.6 / 4.2 / 5.7 ms | 93 | 42.0 / 55.5 / 60.9 ms |
| 8 | 1,992 | 3.8 / 6.6 / 9.0 ms | 102 | 75.1 / 114.7 / 141.9 ms |
| 16 | 2,383 | 6.3 / 11.3 / 15.2 ms | 104 | 140.3 / 264.5 / 318.3 ms |

### Manual check: what HNSW misses at 1M (`11_inspect_matches.py`)

The five example queries from our slides, exact top 10 vs HNSW
(`m=16, ef_construction=64`). Full tables with every profile:
`results/inspect_matches_1m.md`.

| Query | Found of true top 10 (ef 40 / 100) | What the misses were |
|---|---|---|
| "UX researcher who runs usability studies" | 10 / 10 | - |
| "climate change, GIS and environmental fieldwork" | 10 / 10 | - |
| "someone who knows machine learning and worked on chatbots" | 3 / 3 | Harmless: replaced by full-stack / ML engineers almost as similar (0.57-0.58 vs 0.59-0.62) |
| "natural language processing research" | 4 / 4 | Lost the best match (an NLP research scientist, 0.50) and two AI researchers; returned technical writers and typists (0.32-0.33) |
| "startup founder looking for a technical co-founder" | 0 / 0 | Missed all ten startup founders / CEOs (0.51-0.60); returned handymen and "aspiring entrepreneurs" (0.40-0.42) |

### New students without rebuilding the index (`12_new_students.py`), 100k

1,000 new profiles arrive after the index is built, each inserted in its own
transaction. Half of the 50 queries start from a new student, so they check
that new students can be found.

| Strategy | Cost to add 1,000 students | Search median | Recall@10 (all / queries aimed at new students) |
|---|---|---|---|
| No index | 1.3 ms each (1.3 s) | 56.3 ms | 1.000 / 1.000 |
| HNSW, insert into the graph | 5.0 ms each (5.0 s) | 3.6 ms | 0.996 / 0.996 |
| HNSW, insert then rebuild | 1.4 ms each + 41 s rebuild | 4.3 ms | 0.996 / 0.996 |
| IVFFlat built on old data, no rebuild | 1.9 ms each (1.9 s) | 7.6 ms | 0.998 / 1.000 |
| Hybrid: HNSW on base + small unindexed table for new rows | 1.1 ms each (1.1 s) | 3.7 ms | 0.998 / 0.996 |

### Hybrid as new students keep arriving: when to rebuild (`13_hybrid_breakeven.py`), 100k

The hybrid design from above, with the new-students table growing 1,000 at a
time up to 20,000. Fast part = HNSW (`ef_search=100`) on the 100k base; slow
part = exact scan of the unindexed new-students table; hybrid = both merged.
Every 5,000 students the index is rebuilt over base + new students to
measure the rebuild cost. Medians over 50 queries.

| New students | Fast part | Slow part | Hybrid total | Recall: hybrid / index only | Full rebuild |
|---|---|---|---|---|---|
| 0 | 2.9 ms | - | 2.7 ms | 0.962 / 0.962 | 13.1 s |
| 1,000 | 2.6 ms | 1.4 ms | 3.6 ms | 0.964 / 0.928 | |
| 5,000 | 2.9 ms | 2.6 ms | 4.8 ms | 0.964 / 0.878 | 15.5 s |
| 10,000 | 2.9 ms | 4.7 ms | 6.7 ms | 0.968 / 0.840 | 17.7 s |
| 15,000 | 3.3 ms | 5.8 ms | 9.3 ms | 0.974 / 0.800 | 20.0 s |
| 20,000 | 2.5 ms | 8.2 ms | 12.2 ms | 0.974 / 0.768 | 18.3 s |

A freshly rebuilt index answers in 2.7-3.6 ms at every size, i.e. back to
the fast part alone. All 21 steps: `results/hybrid_breakeven_100k.csv`.

**Breakeven.** The slow part adds ~0.4 ms per search for every 1,000 new
students. Rebuilding removes that but costs 13-20 s once. The rebuild pays
off when the extra search time since the last rebuild exceeds the rebuild
time, which depends on how often people search:

| Searches per new sign-up | Rebuild after about |
|---|---|
| 1 (quiet app) | 9,000 new students |
| 10 | 2,000 new students |
| 100 | fewer than 1,000 new students |
| 1,000 (busy app) | fewer than 1,000 new students |

### Filtered search: vector search plus a SQL filter (`14_filtered_search.py`), 1M

In the manual coding of the 1M results, a query for a PhD student in biology
returned seasoned biologists. Vector search ranks by meaning only, so it
cannot enforce hard criteria. The usual fix is a SQL filter next to the
vector ordering (`WHERE degree_level = 'Graduate' ORDER BY embedding <=> q
LIMIT 10`). The dataset has no PhD level; `Graduate` is the closest.

Exact top 5 for "PhD student in biology" (`results/filtered_example_1m.md`):

| # | No filter | `WHERE degree_level = 'Graduate'` |
|---|---|---|
| 1 | Biological scientist, High school, 93 | Life/physical/social science technician, Graduate, 62 |
| 2 | No occupation, Bachelor, 23 | Life/physical/social science technician, Graduate, 36 |
| 3 | Life/physical/social science technician, Graduate, 62 | Teaching assistant, Graduate, 39 |
| 4 | Life/physical/social science technician, Graduate, 36 | Teaching assistant, Graduate, 32 |
| 5 | Biological scientist, Bachelor, 50 | Teaching assistant, Graduate, 32 |

The filter enforces the degree. How good the ranking is within the filtered
set is a search-quality question for the retrieval team.

The catch for indexing: HNSW returns the `ef_search` (100) nearest rows first
and the filter runs afterwards, so a selective filter leaves fewer than 10
results. pgvector 0.8 can keep scanning until enough rows pass
(`hnsw.iterative_scan`). We tested six filters from 100% to 0.01% of rows,
30 queries each (18 text queries, 12 profile vectors), against the exact
filtered top 10. Medians after a full warm-up pass.

| Filter (share of rows) | HNSW default: rows returned / recall | HNSW + iterative scan (relaxed): rows / recall | Latency with iterative scan: inline / separate | Planner with B-tree on filter columns: plan, recall, latency (separate) |
|---|---|---|---|---|
| none (100%) | 10 / 0.86 | 10 / 0.86 | 5.8 / 6.2 ms | HNSW, 0.86, 6.3 ms |
| Bachelor (15.8%) | 6.8 / 0.54 | 10 / 0.75 | 5.7 / 7.0 ms | HNSW, 0.75, 14 ms |
| Graduate (9.5%) | 5.7 / 0.48 | 9.9 / 0.75 | 5.9 / 8.6 ms | HNSW, 0.75, 10 ms |
| Graduate, age < 30 (0.9%) | 2.4 / 0.23 | 9.0 / 0.76 | 21 / 155 ms | HNSW, 0.76, 313 ms |
| state WY (0.17%) | 0.2 / 0.02 | 10 / 0.85 | 124 / 1,573 ms | B-tree + exact sort, 1.00, 23 ms |
| Graduate, state WY (0.01%, 110 rows) | 0.1 / 0.01 | 3.4 / 0.28 | 193 / 3,359 ms | B-tree + exact sort, 1.00, 1.9 ms |

An exact filtered scan without any index takes 225-385 ms. The unfiltered
HNSW recall here (0.86) is below the main benchmark's (0.92-0.95), because
more of these queries are text queries (see finding 7). At 100k the pattern
is the same with higher recall (0.93-0.95 with iterative scan):
`results/filtered_search_100k.csv`. All modes and both designs:
`results/filtered_search_1m.csv`.

## Findings

1. **Separate table is the right schema, and the gap grows with realistic
   profiles.** With an index, inline and separate are equally fast, because
   the index stores its own copy of each vector. Without one, the separate
   table is 4x faster at 100k and 12x faster at 1M (246 ms vs 2.9 s). The
   reason is TOAST: an inline row (4.9 KB) does not fit on a page with its
   vector, so Postgres moves the vector out of line into the TOAST table
   (at 100k the inline TOAST table is 169 MB larger than the profile table's,
   ≈ 100k x 1.5 KB of vectors; at 1M, 3.9 GB vs 2.2 GB). Every exact scan has
   to fetch each vector back. At 1M the inline table (5.5 GB) no longer fits
   in memory either, while `user_embeddings` (1.6 GB, no TOAST) does. On the
   short template bios the gap was only 1.3-1.4x.
2. **Up to 100k, HNSW is the clear winner.** It reaches 0.99 recall in
   4-5 ms vs ~11 ms for IVFFlat, and degrades gracefully at low settings,
   where IVFFlat drops to 0.74. `ef_search` 100-200 is the range to use
   (0.97-0.99 recall).
3. **At 1M distinct profiles, HNSW with the default build settings loses its
   edge.** Recall at `ef_search=100` falls to 0.92-0.95 (0.975 on template
   data), and even `ef_search=400` reaches only 0.97-0.98. At recall ≈0.95-0.97
   IVFFlat is about as fast (probes 10-20, 7-18 ms vs HNSW 6-12 ms), builds 3x
   faster (1 min vs 3.3 min) and is 20% smaller. HNSW is still better when
   speed matters more than the last few percent of recall, and it does not
   need retraining as data grows. The likely fix is a denser graph (`m = 24-32`,
   `ef_construction = 128+`), which costs more build time and memory: the
   next experiment.
4. **Template data makes indexes look better than they are.** On distinct
   texts HNSW loses 2-3 points of recall at 100k and 3-10 points at 1M at the
   same settings. Benchmarks should use data as varied as production data.
5. **A half-precision index is a free win.** `halfvec` cut the HNSW index by
   43% (195 -> 112 MB) and the build by 28%, with the same recall and slightly
   faster queries. Since index memory is what eventually pushes vectors out of
   Postgres (side project), this roughly doubles how many vectors one Postgres
   can serve from RAM.
6. **Under concurrent load, the index is what keeps tail latency flat.**
   With HNSW, one laptop Postgres served ~2,000 queries/s with p99 = 9 ms
   (8 clients) and 2,400 queries/s with p99 = 15 ms (16 clients). Without an
   index, throughput saturates at ~100 queries/s and p99 climbs to 318 ms.
   For scale: Uber's target was p99 < 100 ms at 2,000 queries/s, over
   1.5 billion vectors on a cluster; at 100k vectors one Postgres meets that
   target with a wide margin.
7. **At 1M, HNSW fails on rare topics, and the average recall hides it.**
   Reading the actual results for five text queries: HNSW was perfect for
   common topics (UX design, environmental science) but found only 0-4 of the
   true top 10 for rare ones. For "startup founder" it missed every founder and
   returned handymen; raising `ef_search` from 40 to 100 did not help. The
   greedy graph walk never reaches small, isolated groups. These five text
   queries averaged 0.54 recall, while the benchmark's 50-query average was
   0.92-0.95, because most benchmark queries start from an existing profile
   and are easy to find. Not every miss hurts (for "chatbots" the replacements
   were as good), so results should be read, not just counted.
8. **New students do not need an index rebuild (at 100k).** Inserting
   straight into HNSW costs 5 ms per sign-up (4x a plain insert) and new
   students are found right away (0.996 recall). Rebuilding after each batch
   cost 41 s for no gain in recall. A hybrid design (untouched HNSW plus a
   small unindexed table for new rows, merged at query time) had the cheapest
   inserts and the same speed and recall, but its side table must be folded
   into the index periodically, since its scan grows with every sign-up.
   IVFFlat also coped, because these new students resemble the old ones; new
   kinds of profiles (data drift) would hurt it, and we did not test that.
9. **The hybrid's slow part grows linearly, so it needs a rebuild schedule.**
   Each 1,000 unindexed new students add ~0.4 ms to every search (2.7 ms ->
   12.2 ms at 20,000). Skipping the slow part is not an option: the index
   alone loses the new students and recall falls from 0.96 to 0.77. With
   rebuilds costing 13-20 s at 100k, a quiet app (1 search per sign-up)
   should rebuild every ~9,000 new students, an app with 10 searches per
   sign-up every ~2,000, and a busy app (100+) almost immediately. For busy
   apps the hybrid is therefore not worth it: inserting straight into HNSW
   (5 ms per sign-up, finding 8) avoids both the slow part and the rebuilds.
   The hybrid suits quiet apps and bulk loads, where it keeps inserts cheapest.
10. **The trade-off only appears with scale.** At 3k, HNSW is near-exact at
   every setting and an exact scan of the separate table takes 1.9 ms; an
   index is not worth its cost there.
11. **Filters break HNSW unless iterative scan is on, and rare filters need a
   B-tree instead.** With pgvector's default settings, filtering on
   `Graduate` (9.5% of rows) returned only 5.7 of 10 results on average, and
   a filter on 0.17% of rows returned almost nothing. This is silent: no
   error, just fewer results. `hnsw.iterative_scan = relaxed_order` fixes the
   count for filters down to about 1% at almost no cost (6-9 ms). For rarer
   filters an ordinary B-tree on the filter column plus an exact sort is both
   exact and fast (2-23 ms), and the planner chose it by itself for the state
   filters. The weak spot is around 1%: the planner still picks HNSW, returns
   9 of 10 with 0.76 recall, and takes 155-313 ms on the separate design.
   **Storage matters here:** with the separate design every candidate the
   iterative scan checks needs a join to `users` to read the filter column,
   so rare filters were 7-17x slower than inline (1.6 s vs 124 ms for WY).
   Copying the few filter columns (`degree_level`, `home_state`) into
   `user_embeddings` should keep the table narrow and avoid the join; we did
   not test this.

## Recommendation (updated)

- **Schema:** separate `user_embeddings` table.
- **Index:** HNSW on `halfvec`, `m = 16, ef_construction = 64`, query with
  `hnsw.ef_search = 100` (0.97-0.98 recall at 100k), 200 when 0.99 is needed.
- **Beyond ~1M vectors:** re-tune the build (`m`, `ef_construction`) and
  measure recall on real data before trusting the defaults; IVFFlat with
  `probes` 10-20 is a reasonable, cheaper alternative if the data is static.
- **Filtered search:** set `hnsw.iterative_scan = relaxed_order` (and re-sort
  the results), add B-tree indexes on the filter columns so the planner can
  switch to an exact scan for rare filters, and keep the filter columns next
  to the vector (in `user_embeddings`) to avoid a join per candidate.

## Limitations

- 50 queries per configuration; 35 of them start from an existing profile's
  vector, which makes recall optimistic: at 1M, five real text queries
  averaged 0.54 recall vs 0.92-0.95 for the full set (finding 7). Recall
  differences < 0.03 between builds are noise.
- The new-students test inserts profiles similar to the existing ones; it
  does not cover drift (new kinds of profiles), where IVFFlat would degrade.
- One laptop, single run per configuration, warm cache; the load test runs
  the clients on the same machine as the database.
- Only the default HNSW build parameters were tested at 1M.
- Filtered search: 30 queries per filter and one index build. Iterative scan
  ran with pgvector's default `hnsw.max_scan_tuples` (20,000), which is why
  the 0.01% filter still came back short. Copying filter columns into
  `user_embeddings` and partial indexes were not tested.
- Nemotron is US general-population data (including minors and retirees), not
  students. This does not change index behaviour, but it is not the Studyond
  population.

## Reproduce

```bash
python 07_build_profiles.py            # data/raw/nemotron/*.parquet -> data/profiles_1m.parquet
python 08_embed_profiles.py            # all 1M embeddings (resumable; 100000 for the first 100k only)
python 05_build_benchmark_data.py 3k 100k 1m
python 06_benchmark.py 3k 100k 1m
python 09_halfvec_index.py 100k
python 10_load_test.py 100k
python 11_inspect_matches.py           # needs bench_1m
python 12_new_students.py 100000
python 13_hybrid_breakeven.py 100000 20000
python 14_filtered_search.py 100k && python 14_filtered_search.py 1m
```
