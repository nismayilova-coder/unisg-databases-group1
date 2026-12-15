"""
Concurrent load test: throughput and tail latency with many users searching
at once (Uber's metric: p99 latency at a target queries-per-second).

On bench_<size> (separate design) it runs, for each setup and each number of
concurrent clients, a fixed time window in which every client sends
"top 10 most similar profiles" queries back to back:

  setups:  HNSW (ef_search = 100, the recommended setting)
           no index (exact scan)
  clients: 1, 2, 4, 8, 16

Each client is a separate process with its own connection, so the Python
client is not the bottleneck. Queries are drawn at random from 500 vectors
(15 text queries + 485 profile vectors with noise) so caching one query does
not flatter the result. The first seconds of each window are a warm-up and
are not counted.

Usage: python 10_load_test.py [100k]   (default: 100k)
Output: results/load_<size>.csv
"""

import csv
import importlib
import multiprocessing as mp
import random
import sys
import time

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

bench = importlib.import_module("06_benchmark")
evaluate = importlib.import_module("04_evaluate")

CLIENTS = [1, 2, 4, 8, 16]
WARMUP_S = 3
MEASURE_S = 15
N_QUERIES = 500
EF_SEARCH = 100
FIELDS = ["size", "setup", "clients", "queries", "qps", "p50_ms", "p95_ms", "p99_ms", "max_ms"]


def make_queries(cur, schema, rows):
    model = SentenceTransformer(bench.MODEL_NAME)
    text = model.encode([t["query"] for t in evaluate.QUERIES], normalize_embeddings=True)
    rng = np.random.default_rng(bench.SEED)
    ids = rng.choice(np.arange(1, rows + 1), N_QUERIES - len(text), replace=False).tolist()
    cur.execute(f"SELECT embedding FROM {schema}.user_embeddings WHERE user_id = ANY(%s)", (ids,))
    profiles = np.array([r[0].to_numpy() for r in cur.fetchall()])
    profiles += rng.normal(0, 0.01, profiles.shape)
    profiles /= np.linalg.norm(profiles, axis=1, keepdims=True)
    return np.vstack([text, profiles]).astype(np.float32)


def client(args):
    """One simulated user: query back to back until the window ends.
    Returns latencies (ms) of queries that started after the warm-up."""
    sql, use_index, queries, start_at, seed = args
    conn = psycopg2.connect(bench.DB_DSN)
    register_vector(conn)
    cur = conn.cursor()
    if use_index:
        cur.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
        cur.execute("SET enable_seqscan = off")
    rng = random.Random(seed)
    measure_from = start_at + WARMUP_S
    stop_at = measure_from + MEASURE_S
    while time.time() < start_at:
        time.sleep(0.001)
    latencies = []
    while (t0 := time.time()) < stop_at:
        cur.execute(sql, {"q": queries[rng.randrange(len(queries))]})
        cur.fetchall()
        if t0 >= measure_from:
            latencies.append((time.time() - t0) * 1000)
    conn.close()
    return latencies


def percentile(values, p):
    return float(np.percentile(values, p)) if values else float("nan")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "100k"
    rows = bench.SIZES[label]
    schema = f"bench_{label}"
    conn = psycopg2.connect(bench.DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    cur.execute(f"DROP INDEX IF EXISTS {schema}.load_hnsw_idx")
    queries = make_queries(cur, schema, rows)
    sql = bench.query_sql(schema, "separate")

    with open(bench.RESULTS_DIR / f"load_{label}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for setup, use_index in [(f"HNSW ef_search={EF_SEARCH}", True), ("no index (exact)", False)]:
            if use_index:
                for setting, value in bench.BUILD_SETTINGS.items():
                    cur.execute(f"SET {setting} = '{value}'")
                print(f"building HNSW on {schema}.user_embeddings ...", flush=True)
                cur.execute(f"""
                    CREATE INDEX load_hnsw_idx ON {schema}.user_embeddings
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})""")
            print(f"\n{setup}")
            for n in CLIENTS:
                with mp.Pool(n) as pool:
                    # Start every worker process first (each re-imports this
                    # script), so all clients begin the window together.
                    pool.map(abs, range(n), chunksize=1)
                    start_at = time.time() + 0.5
                    parts = pool.map(client, [(sql, use_index, queries, start_at, i)
                                              for i in range(n)])
                lat = [x for part in parts for x in part]
                row = {"size": label, "setup": setup, "clients": n, "queries": len(lat),
                       "qps": round(len(lat) / MEASURE_S, 1),
                       "p50_ms": round(percentile(lat, 50), 2),
                       "p95_ms": round(percentile(lat, 95), 2),
                       "p99_ms": round(percentile(lat, 99), 2),
                       "max_ms": round(max(lat), 2)}
                writer.writerow(row)
                f.flush()
                print(f"  {n:2d} clients: {row['qps']:7.1f} queries/s  p50 {row['p50_ms']:7.2f} ms  "
                      f"p95 {row['p95_ms']:7.2f} ms  p99 {row['p99_ms']:7.2f} ms", flush=True)
            if use_index:
                cur.execute(f"DROP INDEX {schema}.load_hnsw_idx")
    conn.close()


if __name__ == "__main__":
    main()
