# Storage & Indexing benchmark (draft)

*Team: Storage & Indexing. Data: 384-dim all-MiniLM-L6-v2 embeddings,
cosine distance, Postgres 18 + pgvector 0.8 in Docker (8 GB RAM, 11 CPUs,
default `shared_buffers` 128 MB) on a MacBook. Scripts: `bench/`.*

## Recommendation

- **Schema: keep the embedding in a separate `user_embeddings` table**
  (`user_id` primary key and foreign key to `users`). Indexed search is equally
  fast in both designs, but exact (unindexed) scans are 1.3-3.6x faster on the
  narrow table, and the split makes re-embedding, model versioning and
  dropping/rebuilding vectors independent of the profile data.
- **Index: HNSW** (`m = 16, ef_construction = 64`, query with
  `hnsw.ef_search = 100`). At 1M vectors it answers in about 0.4 ms with 97.5%
  recall@10, versus 147 ms for an exact scan. IVFFlat needs about 4 ms for 93%
  recall and about 90 ms to match HNSW's accuracy. The price is a 12x slower
  build (6.8 vs 0.55 min at 1M) and a 17% larger index.

## Method

- **Data.** 3,000 real enriched profiles (embeddings of `enriched_about`), plus
  synthetic profiles from `01_generate_profiles.py` (different seed), each
  embedded with the same model, to reach 100k and 1M rows.
- **Designs.** A: `bench_inline_<n>` holds profile columns and the vector.
  B: `bench_users_<n>` (profile) + `bench_emb_<n>(user_id, embedding)`; queries
  take the top 10 from the vector table, then join to users.
- **Indexes.** None (exact scan), HNSW (`m=16, ef_construction=64`;
  `ef_search` 40/100/200), IVFFlat (`lists = rows/1000`, min 10; `probes`
  1/10/20% of lists). `vector_cosine_ops` throughout.
- **Queries.** 20 natural-language queries (`bench/queries.py`), each run 5 times;
  we report the median `Execution Time` from `EXPLAIN (ANALYZE)`.
- **Accuracy.** Recall@10 against the exact top 10, plus a distance ratio
  (mean distance of returned top 10 / exact top 10; 1.0 = as good as exact).
  The synthetic generator produces some identical bios, so even exact
  re-runs only reach ~0.97 recall at 1M: ties are broken arbitrarily. The
  distance ratio shows those results are as close as the exact ones.

## Results

### 1M vectors

![Accuracy vs speed at 1M](../bench/results/tradeoff_1000000.png)

| Design | Index | Setting | Build | Index size | Median query | Recall@10 |
|---|---|---|---|---|---|---|
| inline | none | - | - | - | 147 ms | 0.965 |
| separate | none | - | - | - | 114 ms | 0.975 |
| inline | HNSW | ef_search=40 | 406 s | 1,828 MB | 0.21 ms | 0.970 |
| inline | HNSW | ef_search=100 | | | 0.39 ms | 0.975 |
| inline | HNSW | ef_search=200 | | | 0.67 ms | 0.980 |
| separate | HNSW | ef_search=100 | 438 s | 1,827 MB | 0.48 ms | 0.975 |
| inline | IVFFlat | probes=1 | 33 s | 1,567 MB | 0.36 ms | 0.620 |
| inline | IVFFlat | probes=10 | | | 3.97 ms | 0.930 |
| inline | IVFFlat | probes=200 | | | 88.8 ms | 0.975 |
| separate | IVFFlat | probes=10 | 33 s | 1,567 MB | 3.64 ms | 0.945 |

Table data: 1,976 MB (inline) vs 1,884 MB (users + user_embeddings).

### Scaling

| Rows | Exact scan inline / separate | HNSW ef=100 | IVFFlat (best ≥0.95 recall) | HNSW build / size | IVFFlat build / size |
|---|---|---|---|---|---|
| 3k | 2.4 / 0.65 ms | (planner uses seq scan) | (planner uses seq scan) | 0.4 s / 6 MB | 0.04 s / 5 MB |
| 100k | 18.2 / 12.9 ms | 0.43 ms, recall 0.995 | 5.1 ms (probes=20), 0.995 | 7 s / 193 MB | 1.9 s / 157 MB |
| 1M | 147 / 114 ms | 0.39 ms, recall 0.975 | 88.8 ms (probes=200), 0.975 | 406 s / 1,828 MB | 33 s / 1,567 MB |

Exact-scan time grows linearly with rows; HNSW query time barely moves
between 100k and 1M. That is the whole argument for an index.

## Findings and trade-offs

1. **The index makes the schema choice irrelevant for indexed search.** With
   HNSW, inline and separate are within ~0.1 ms of each other at every size.
2. **Without an index, the narrow table wins.** A sequential scan reads every
   page; the inline table drags names, bios and skills along with every vector.
   Separate was 3.6x faster at 3k, 1.4x at 100k and 1.3x at 1M (rows are
   dominated by the 1.5 KB vector as bios get shorter in the synthetic set).
3. **HNSW dominates IVFFlat on the speed/accuracy curve.** IVFFlat is only
   competitive at `probes=1`, where it misses about 40% of the true top 10.
4. **HNSW is expensive to build and big.** 6.8 minutes and 1.8 GB for 1M
   384-dim vectors, i.e. about 1.8 GB of RAM per million vectors to keep it
   cached. Builds needed `maintenance_work_mem = 1GB` and a larger Docker
   `shm_size` (the default 64 MB made parallel builds fail with "No space left
   on device").
5. **The planner can silently skip the index.** At 3k rows with
   `ef_search >= 100` (or `probes = 10`), Postgres estimated a sequential scan
   as cheaper and never touched the index (0/20 queries). It must be checked
   with `EXPLAIN`, not assumed.
6. **Benchmark data must be realistic.** Our first 1M dataset added noise to
   copies of the 3,000 real vectors. HNSW recall fell to 0.5-0.8 because each
   profile had ~330 near-identical twins. With real embeddings of distinct
   texts, recall at the same settings is 0.97-0.98
   (`bench/results/noisy_copies/` keeps the flawed run for comparison).

### Implementation and maintenance complexity

| | Inline | Separate table |
|---|---|---|
| Schema | 1 table | 2 tables + FK; join for profile fields |
| Profile edit | rewrites the row incl. 1.5 KB vector | touches only `users` |
| Re-embed / new model | rewrite the big table | add or swap a table; old one stays live |
| Deletes | automatic | `ON DELETE CASCADE` keeps them consistent |

| | HNSW | IVFFlat |
|---|---|---|
| Build | slow, memory-hungry | fast |
| Empty-table start | works, quality kept as rows are added | needs data first: lists are trained on existing rows; quality degrades as data drifts, so periodic `REINDEX` |
| Tuning knobs | `m`, `ef_construction`, `ef_search` | `lists`, `probes` (must be re-chosen as the table grows) |

## Limitations and next steps

- Single machine, warm cache, one connection; no concurrent load.
- Insert/update cost with each index in place was not measured yet: the
  natural next experiment for "maintenance complexity".
- Filtered search (e.g. `WHERE field = ...` with HNSW) is not covered here;
  see the Search & Retrieval team.
