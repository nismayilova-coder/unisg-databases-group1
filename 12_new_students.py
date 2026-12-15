"""
Maintenance experiment: 1,000 new students sign up after the index is built.
How should they get into the search without rebuilding the index each time?

Base: the first BASE profiles of data/embeddings_1m.npy (default 100k).
New students: the next 1,000 profiles, inserted one at a time (one
transaction each), the way sign-ups arrive. Five strategies:

  no index          one table, no vector index: always exact, slow search
  hnsw insert       HNSW built on the base, new rows inserted into the graph
  hnsw rebuild      new rows inserted without an index, then HNSW rebuilt
  ivfflat stale     IVFFlat built on the base, new rows added to clusters
                    that were trained on the old data, no rebuild
  hybrid            HNSW on the base table is never touched; new rows go to a
                    small `delta` table with no index; every search takes the
                    top 10 from both and merges them (rebuild only now and
                    then, folding delta into base)

Measured per strategy: time to add the 1,000 students (per student and
total, including any rebuild), search latency, recall@10 over all queries and
over queries aimed at new students. 50 queries: 25 start from a random base
profile, 25 from a random new student (each with a little noise).
The truth is an exact search over base + new.

Usage: python 12_new_students.py [base_rows]   (default: 100000)
Output: results/new_students_<base>.csv
"""

import csv
import importlib
import io
import statistics
import sys
import time

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector

bench = importlib.import_module("06_benchmark")

DIM = 384
N_NEW = 1_000
N_QUERIES = 25          # per group (base / new)
EF_SEARCH = 100
PROBES = 10
SCHEMA = "fresh"
FIELDS = ["base_rows", "strategy", "add_total_s", "add_per_student_ms", "rebuild_s",
          "median_ms", "p95_ms", "recall_all", "recall_new_queries"]


def copy_vectors(cur, table, start_id, vectors):
    buf = io.StringIO()
    for i, v in enumerate(vectors):
        buf.write(f"{start_id + i}\t[{','.join(f'{x:.6f}' for x in v)}]\n")
    buf.seek(0)
    cur.copy_expert(f"COPY {table} (user_id, embedding) FROM STDIN", buf)


def create_table(cur, name, base, base_vectors):
    cur.execute(f"DROP TABLE IF EXISTS {SCHEMA}.{name}")
    cur.execute(f"CREATE TABLE {SCHEMA}.{name} (user_id INTEGER PRIMARY KEY, "
                f"embedding vector({DIM}) NOT NULL)")
    if base:
        copy_vectors(cur, f"{SCHEMA}.{name}", 1, base_vectors)
        cur.execute(f"VACUUM ANALYZE {SCHEMA}.{name}")


def build_index(cur, table, kind, rows):
    t0 = time.perf_counter()
    if kind == "hnsw":
        cur.execute(f"CREATE INDEX ON {SCHEMA}.{table} USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})")
    else:
        cur.execute(f"CREATE INDEX ON {SCHEMA}.{table} USING ivfflat (embedding vector_cosine_ops) "
                    f"WITH (lists = {bench.ivf_lists(rows)})")
    return time.perf_counter() - t0


def add_one_by_one(cur, table, start_id, vectors):
    """Each sign-up is its own INSERT and commit (autocommit connection)."""
    t0 = time.perf_counter()
    for i, v in enumerate(vectors):
        cur.execute(f"INSERT INTO {SCHEMA}.{table} (user_id, embedding) VALUES (%s, %s)",
                    (start_id + i, v))
    return time.perf_counter() - t0


def top_sql(table):
    return (f"SELECT user_id, embedding <=> %(q)s AS dist FROM {SCHEMA}.{table} "
            f"ORDER BY embedding <=> %(q)s LIMIT {bench.K}")


def hybrid_sql():
    return (f"SELECT user_id, dist FROM (({top_sql('hybrid_base')}) UNION ALL "
            f"({top_sql('hybrid_delta')})) both_parts ORDER BY dist LIMIT {bench.K}")


def search(cur, sql, queries, settings):
    for setting in settings:
        cur.execute(setting)
    for q in queries:                      # warm-up
        cur.execute(sql, {"q": q})
        cur.fetchall()
    latencies, results = [], []
    for q in queries:
        t0 = time.perf_counter()
        cur.execute(sql, {"q": q})
        results.append([r[0] for r in cur.fetchall()])
        latencies.append((time.perf_counter() - t0) * 1000)
    cur.execute("RESET ALL")
    return latencies, results


def recall(results, truth):
    return statistics.mean(len(set(r) & set(t)) / bench.K for r, t in zip(results, truth))


def main():
    base_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    all_vectors = np.load("data/embeddings_1m.npy", mmap_mode="r")
    base = np.array(all_vectors[:base_rows])
    new = np.array(all_vectors[base_rows:base_rows + N_NEW])
    new_start = base_rows + 1

    rng = np.random.default_rng(bench.SEED)
    picks = np.vstack([base[rng.choice(base_rows, N_QUERIES, replace=False)],
                       new[rng.choice(N_NEW, N_QUERIES, replace=False)]])
    picks = picks + rng.normal(0, 0.01, picks.shape)
    queries = [v.astype(np.float32) / np.linalg.norm(v) for v in picks]

    conn = psycopg2.connect(bench.DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    cur.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    for setting, value in bench.BUILD_SETTINGS.items():
        cur.execute(f"SET {setting} = '{value}'")
    build_settings = [f"SET {s} = '{v}'" for s, v in bench.BUILD_SETTINGS.items()]

    rows_out = []

    def record(strategy, add_s, rebuild_s, latencies, results):
        row = {"base_rows": base_rows, "strategy": strategy,
               "add_total_s": round(add_s + rebuild_s, 2),
               "add_per_student_ms": round(add_s / N_NEW * 1000, 3),
               "rebuild_s": round(rebuild_s, 1),
               "median_ms": round(statistics.median(latencies), 2),
               "p95_ms": round(bench.p95(latencies), 2),
               "recall_all": round(recall(results, truth), 3),
               "recall_new_queries": round(recall(results[N_QUERIES:], truth[N_QUERIES:]), 3)}
        rows_out.append(row)
        print(f"  {strategy:15s} add {row['add_per_student_ms']:7.3f} ms/student "
              f"(+ rebuild {row['rebuild_s']:5.1f} s)  search median {row['median_ms']:7.2f} ms  "
              f"recall {row['recall_all']:.3f} (new-student queries {row['recall_new_queries']:.3f})",
              flush=True)

    # 1. No index: also gives the exact truth over base + new.
    print("no index ...", flush=True)
    create_table(cur, "plain", True, base)
    add_s = add_one_by_one(cur, "plain", new_start, new)
    _, truth = search(cur, top_sql("plain"), queries, [])
    latencies, results = search(cur, top_sql("plain"), queries, [])
    record("no index", add_s, 0, latencies, results)
    cur.execute(f"DROP TABLE {SCHEMA}.plain")

    # 2. HNSW, insert new rows into the existing graph.
    print("hnsw insert ...", flush=True)
    create_table(cur, "hnsw_insert", True, base)
    build_index(cur, "hnsw_insert", "hnsw", base_rows)
    add_s = add_one_by_one(cur, "hnsw_insert", new_start, new)
    latencies, results = search(cur, top_sql("hnsw_insert"), queries,
                                [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off"])
    record("hnsw insert", add_s, 0, latencies, results)
    cur.execute(f"DROP TABLE {SCHEMA}.hnsw_insert")

    # 3. HNSW, add rows without an index, then rebuild.
    print("hnsw rebuild ...", flush=True)
    create_table(cur, "hnsw_rebuild", True, base)
    add_s = add_one_by_one(cur, "hnsw_rebuild", new_start, new)
    for s in build_settings:
        cur.execute(s)
    rebuild_s = build_index(cur, "hnsw_rebuild", "hnsw", base_rows + N_NEW)
    latencies, results = search(cur, top_sql("hnsw_rebuild"), queries,
                                [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off"])
    record("hnsw rebuild", add_s, rebuild_s, latencies, results)
    cur.execute(f"DROP TABLE {SCHEMA}.hnsw_rebuild")

    # 4. IVFFlat trained on the base, new rows added without rebuilding.
    print("ivfflat stale ...", flush=True)
    for s in build_settings:
        cur.execute(s)
    create_table(cur, "ivf_stale", True, base)
    build_index(cur, "ivf_stale", "ivfflat", base_rows)
    add_s = add_one_by_one(cur, "ivf_stale", new_start, new)
    latencies, results = search(cur, top_sql("ivf_stale"), queries,
                                [f"SET ivfflat.probes = {PROBES}", "SET enable_seqscan = off"])
    record("ivfflat stale", add_s, 0, latencies, results)
    cur.execute(f"DROP TABLE {SCHEMA}.ivf_stale")

    # 5. Hybrid: indexed base + small unindexed delta table, merged per search.
    print("hybrid ...", flush=True)
    for s in build_settings:
        cur.execute(s)
    create_table(cur, "hybrid_base", True, base)
    build_index(cur, "hybrid_base", "hnsw", base_rows)
    create_table(cur, "hybrid_delta", False, None)
    add_s = add_one_by_one(cur, "hybrid_delta", new_start, new)
    cur.execute(f"ANALYZE {SCHEMA}.hybrid_delta")
    latencies, results = search(cur, hybrid_sql(), queries,
                                [f"SET hnsw.ef_search = {EF_SEARCH}"])
    record("hybrid", add_s, 0, latencies, results)
    cur.execute(f"EXPLAIN {hybrid_sql()}", {"q": queries[0]})
    plan = "\n".join(r[0] for r in cur.fetchall())
    if "hybrid_base_embedding_idx" not in plan:
        print("  WARNING: hybrid base index not used")
    cur.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    conn.close()

    out = bench.RESULTS_DIR / f"new_students_{base_rows // 1000}k.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
