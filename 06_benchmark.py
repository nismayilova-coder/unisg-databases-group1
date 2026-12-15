"""
Benchmarks vector indexes and storage designs on the bench_<size> schemas
built by 05_build_benchmark_data.py.

For every size x storage design (inline / separate) x index (none / HNSW /
IVFFlat) it measures:
  - index build time and index size
  - query latency (median and p95 over the query set)
  - recall@10: share of the true 10 nearest neighbours the query returned.
    The truth comes from exact search with no index, so "none" always has
    recall 1.0 and is the speed baseline.
Each index is swept over its search-time knob (hnsw.ef_search,
ivfflat.probes), which trades speed for recall without rebuilding.

Indexes are built one at a time and dropped afterwards, so the planner can
only ever use the index being measured. On small tables Postgres often decides
a full scan is cheaper than the index; `planner_uses_index` records what it
would pick on its own, and the measurement itself runs with enable_seqscan off
so every index row really measures that index. One EXPLAIN (ANALYZE, BUFFERS) plan per
configuration is saved under results/plans/ to show which plan ran.

Query set: the 15 text queries from 04_evaluate.py (embedded with the same
model) plus 35 random profile vectors with a little noise, i.e. "find people
similar to this person".

Usage: python 06_benchmark.py [3k 100k 1m]   (default: all sizes)
"""

import csv
import importlib
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

evaluate = importlib.import_module("04_evaluate")

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"
SIZES = {"3k": 3_000, "100k": 100_000, "1m": 1_000_000}
K = 10
N_PROFILE_QUERIES = 35
SEED = 7

# Build settings, recorded in the results. pgvector defaults for HNSW.
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64
# 4GB so the 1M-row HNSW graph (~2-3 GB) is built fully in memory; pgvector
# slows down sharply once the graph no longer fits.
BUILD_SETTINGS = {"maintenance_work_mem": "4GB", "max_parallel_maintenance_workers": "4"}

HNSW_EF_SEARCH = [10, 20, 40, 100, 200, 400]   # 40 is the pgvector default
IVF_PROBES = [1, 2, 5, 10, 20, 50, 100]        # 1 is the pgvector default

RESULTS_DIR = Path("results")
PLANS_DIR = RESULTS_DIR / "plans"
FIELDS = ["size", "rows", "design", "index", "param", "param_value", "build_s",
          "index_mb", "table_mb", "planner_uses_index", "median_ms", "p95_ms",
          "recall_at_10"]


def ivf_lists(rows):
    """pgvector's guidance: rows / 1000 up to 1M rows, sqrt(rows) above."""
    return max(1, rows // 1000) if rows <= 1_000_000 else int(math.sqrt(rows))


def query_sql(schema, design):
    if design == "inline":
        return f"""
            SELECT id, name, field, embedding <=> %(q)s AS dist
            FROM {schema}.users_inline
            ORDER BY embedding <=> %(q)s
            LIMIT {K}"""
    # Nearest neighbours first, then join only those K rows to the profiles.
    return f"""
        SELECT u.id, u.name, u.field, nn.dist
        FROM (
            SELECT user_id, embedding <=> %(q)s AS dist
            FROM {schema}.user_embeddings
            ORDER BY embedding <=> %(q)s
            LIMIT {K}
        ) nn
        JOIN {schema}.users u ON u.id = nn.user_id
        ORDER BY nn.dist"""


def vector_table(schema, design):
    return f"{schema}.users_inline" if design == "inline" else f"{schema}.user_embeddings"


def make_queries(cur, schema, rows):
    model = SentenceTransformer(MODEL_NAME)
    text_vecs = model.encode([t["query"] for t in evaluate.QUERIES], normalize_embeddings=True)

    rng = np.random.default_rng(SEED)
    ids = rng.choice(np.arange(1, rows + 1), N_PROFILE_QUERIES, replace=False).tolist()
    cur.execute(f"SELECT embedding FROM {schema}.user_embeddings WHERE user_id = ANY(%s)", (ids,))
    profile_vecs = np.array([r[0].to_numpy() for r in cur.fetchall()])
    profile_vecs += rng.normal(0, 0.01, profile_vecs.shape)
    profile_vecs /= np.linalg.norm(profile_vecs, axis=1, keepdims=True)

    return [v.astype(np.float32) for v in np.vstack([text_vecs, profile_vecs])]


def run_queries(cur, sql, queries, truth=None):
    """Warm-up pass, then a timed pass. Returns (latencies_ms, result ids)."""
    for q in queries:
        cur.execute(sql, {"q": q})
        cur.fetchall()
    latencies, results = [], []
    for q in queries:
        t0 = time.perf_counter()
        cur.execute(sql, {"q": q})
        rows = cur.fetchall()
        latencies.append((time.perf_counter() - t0) * 1000)
        results.append([r[0] for r in rows])
    return latencies, results


def recall(results, truth):
    return statistics.mean(len(set(r) & set(t)) / K for r, t in zip(results, truth))


def p95(values):
    return sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)]


def uses_index(cur, sql, query, index_name):
    cur.execute("EXPLAIN " + sql, {"q": query})
    return any(index_name in r[0] for r in cur.fetchall())


def save_plan(cur, sql, query, name):
    cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + sql, {"q": query})
    plan = "\n".join(r[0] for r in cur.fetchall())
    (PLANS_DIR / f"{name}.txt").write_text(plan + "\n")
    return plan


def mb(cur, relation):
    cur.execute("SELECT pg_total_relation_size(%s::regclass) / 1048576.0", (relation,))
    return round(float(cur.fetchone()[0]), 1)


def benchmark_size(conn, label, writer):
    rows = SIZES[label]
    schema = f"bench_{label}"
    cur = conn.cursor()
    print(f"\n===== {schema} ({rows:,} rows) =====")
    # Indexes left over from an interrupted run would make the exact-search
    # ground truth below use them and return approximate results.
    for index in ("bench_hnsw_idx", "bench_ivfflat_idx"):
        cur.execute(f"DROP INDEX IF EXISTS {schema}.{index}")
    conn.commit()
    queries = make_queries(cur, schema, rows)

    table_mb = {
        "inline": mb(cur, f"{schema}.users_inline"),
        "separate": mb(cur, f"{schema}.users") + mb(cur, f"{schema}.user_embeddings"),
    }

    def record(design, index, param, value, build_s, index_mb, planner, latencies, rec):
        row = {"size": label, "rows": rows, "design": design, "index": index,
               "param": param, "param_value": value, "build_s": build_s,
               "index_mb": index_mb, "table_mb": table_mb[design],
               "planner_uses_index": planner,
               "median_ms": round(statistics.median(latencies), 2),
               "p95_ms": round(p95(latencies), 2), "recall_at_10": round(rec, 3)}
        writer.writerow(row)
        print(f"  {design:8s} {index:7s} {param:10s}={str(value):5s} "
              f"median {row['median_ms']:8.2f} ms  p95 {row['p95_ms']:8.2f} ms  "
              f"recall {row['recall_at_10']:.3f}  planner picks index: {planner}")

    # Exact search (no vector index) = ground truth and speed baseline.
    truth = None
    for design in ("inline", "separate"):
        sql = query_sql(schema, design)
        latencies, results = run_queries(cur, sql, queries)
        if truth is None:
            truth = results
        record(design, "none", "-", "-", 0, 0, "-", latencies, recall(results, truth))
        save_plan(cur, sql, queries[0], f"{label}_{design}_none")

    for setting, value in BUILD_SETTINGS.items():
        cur.execute(f"SET {setting} = '{value}'")

    lists = ivf_lists(rows)
    indexes = {
        "hnsw": (f"USING hnsw (embedding vector_cosine_ops) "
                 f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})",
                 "hnsw.ef_search", HNSW_EF_SEARCH),
        "ivfflat": (f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})",
                    "ivfflat.probes", [p for p in IVF_PROBES if p < lists] + [lists]),
    }

    for design in ("inline", "separate"):
        sql = query_sql(schema, design)
        for index, (definition, param, values) in indexes.items():
            name = f"{schema}.bench_{index}_idx"
            print(f"  building {index} on {design} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            cur.execute(f"CREATE INDEX bench_{index}_idx ON {vector_table(schema, design)} {definition}")
            conn.commit()
            build_s = round(time.perf_counter() - t0, 1)
            index_mb = mb(cur, name)
            print(f"{build_s}s, {index_mb} MB")

            for value in values:
                cur.execute(f"SET {param} = {value}")
                planner = uses_index(cur, sql, queries[0], f"bench_{index}_idx")
                cur.execute("SET enable_seqscan = off")
                latencies, results = run_queries(cur, sql, queries)
                cur.execute("RESET enable_seqscan")
                record(design, index, param, value, build_s, index_mb, planner, latencies,
                       recall(results, truth))
            cur.execute(f"RESET {param}")
            cur.execute("SET enable_seqscan = off")
            plan = save_plan(cur, sql, queries[0], f"{label}_{design}_{index}")
            cur.execute("RESET enable_seqscan")
            if f"bench_{index}_idx" not in plan:
                print(f"  WARNING: {index} index not used even when forced ({label}, {design})")

            cur.execute(f"DROP INDEX {name}")
            conn.commit()


def main():
    labels = sys.argv[1:] or list(SIZES)
    PLANS_DIR.mkdir(parents=True, exist_ok=True)
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)

    for label in labels:
        with open(RESULTS_DIR / f"benchmark_{label}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            benchmark_size(conn, label, writer)
    conn.close()


if __name__ == "__main__":
    main()
