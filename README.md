# Search & Retrieval with pgvector: Storage & Indexing

Advanced Databases group project (University of St. Gallen), Group 1.
Team: Nilufar Ismayilova and Yijun Zou.

We store 384-dimensional profile embeddings in PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) and answer three questions from the brief, plus one we added:

1. **Storage:** vector inline in the `users` table, or in a separate `user_embeddings` table?
2. **Indexing:** HNSW or IVFFlat, with which settings (speed, recall, size, build time)?
3. **Maintenance:** how do new profiles get into the index, and when should it be rebuilt?
4. **Filters:** what happens when vector search is combined with SQL filters?

**Short answer:** a separate embeddings table plus an HNSW index (on `halfvec`), queried with `ef_search` 100–200. Insert new profiles directly into the index. Turn on `hnsw.iterative_scan` and add B-tree indexes on filter columns. The full write-up is in [`reports/storage_indexing_real_data.md`](reports/storage_indexing_real_data.md).

## Repository layout

| Path | What it is |
|---|---|
| `docker-compose.yml`, `init/` | PostgreSQL 18 + pgvector in Docker; schema and seed SQL for the 3k student profiles |
| `01`–`04` | Our 3,000 student profiles: generation, embedding, keyword/vector/fused search, evaluation |
| `enrichment/` | Scripts used to enrich the 3k profiles (richer, paraphrased bios) |
| `bench/` | **Round 1** benchmark on template-generated data (3k / 100k / 1M) |
| `05`, `06` | Benchmark datasets and the inline vs separate, HNSW vs IVFFlat benchmark |
| `07`, `08` | **Round 2** data: 1M distinct real-text profiles (NVIDIA Nemotron-Personas-USA) and their embeddings |
| `09`–`10` | Half-precision index and concurrent load test |
| `11` | Manual check of what the approximate index misses |
| `12`–`13` | Maintenance: new students, hybrid search and rebuild breakeven |
| `14` | Filtered vector search (iterative scan, B-tree on filter columns) |
| `demo.ipynb`, `demo.py`, `DEMO.md` | Live demo on the 1M profiles (5 steps), with saved output |
| `results/` | Raw results (CSV), query plans and example outputs |
| `reports/` | Benchmark reports and the side project (where embeddings live: Instacart vs Uber) |

## How to run

```bash
pip install -r requirements.txt
docker compose up -d                 # PostgreSQL on localhost:5433
```

Round 2 (real-text profiles), in order:

```bash
huggingface-cli download nvidia/Nemotron-Personas-USA --repo-type dataset --local-dir data/raw/nemotron
python3 07_build_profiles.py         # map the 1M personas to our profile shape -> data/
python3 08_embed_profiles.py         # embed them (about 1.7 h on a laptop)
python3 05_build_benchmark_data.py   # load 3k / 100k / 1M samples into bench_<size> schemas
python3 06_benchmark.py              # storage x index benchmark -> results/benchmark_*.csv
python3 09_halfvec_index.py          # and so on for 10-14
```

The `data/` folder (about 3.8 GB) is not in the repository; scripts 07 and 08 recreate it.
The demo needs an HNSW index on `bench_1m.user_embeddings`; see [`DEMO.md`](DEMO.md).

## Data

- 3,000 synthetic student profiles generated with Faker and enriched with Claude (`profiles_enriched.json`).
- [NVIDIA Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA) (CC BY 4.0): one million synthetic personas, used for the 1M benchmark.
- Embedding model: `all-MiniLM-L6-v2` (384 dimensions, cosine distance).
