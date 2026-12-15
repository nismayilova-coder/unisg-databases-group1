"""
Hybrid search as new students keep arriving, and when to rebuild the index.

The hybrid design (12_new_students.py) keeps the HNSW index on the base table
untouched and puts new students in a small `delta` table with no index. Every
search merges two parts:

  fast part:  HNSW top 10 on the base table
  slow part:  exact top 10 on the delta table (a full scan, so it gets slower
              with every new student)

This script grows the delta table 1,000 students at a time and measures the
fast part, the slow part and the merged search at each size. At a few sizes
it also rebuilds the index the expensive way (copy base + delta into one
table, build HNSW on all of it) to measure the rebuild cost.

Breakeven: the slow part makes every search a little slower. Rebuilding
removes that cost but takes R seconds once. The rebuild pays off once the
extra time spent on searches since the last rebuild exceeds R. That depends
on how often people search, so the breakeven delta size is reported for
10, 100 and 1,000 searches per new sign-up.

Queries (50): the 15 text queries from 04_evaluate.py, 20 random base
profiles and 15 profiles from the first 1,000 new students (so they exist at
every size), each with a little noise. Recall is against an exact search over
base + delta; `recall_fast_only` shows what ignoring the delta would cost.

Usage: python 13_hybrid_breakeven.py [base_rows] [max_delta]
       (default: 100000 20000)
Output: results/hybrid_breakeven_<base>k.csv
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
from sentence_transformers import SentenceTransformer

bench = importlib.import_module("06_benchmark")
evaluate = importlib.import_module("04_evaluate")

DIM = 384
STEP = 1_000
REBUILD_EVERY = 5_000
EF_SEARCH = 100
SEARCHES_PER_SIGNUP = [1, 10, 100, 1_000]
SCHEMA = "breakeven"
FIELDS = ["base_rows", "delta_rows", "fast_ms", "slow_ms", "hybrid_ms", "hybrid_p95_ms",
          "exact_ms", "recall_hybrid", "recall_fast_only", "rebuild_s", "rebuilt_ms",
          "recall_rebuilt"]


def copy_vectors(cur, table, start_id, vectors):
    buf = io.StringIO()
    for i, v in enumerate(vectors):
        buf.write(f"{start_id + i}\t[{','.join(f'{x:.6f}' for x in v)}]\n")
    buf.seek(0)
    cur.copy_expert(f"COPY {SCHEMA}.{table} (user_id, embedding) FROM STDIN", buf)


def top_sql(table):
    return (f"SELECT user_id, embedding <=> %(q)s AS dist FROM {SCHEMA}.{table} "
            f"ORDER BY embedding <=> %(q)s LIMIT {bench.K}")


HYBRID_SQL = (f"SELECT user_id, dist FROM (({top_sql('base')}) UNION ALL "
              f"({top_sql('delta')})) both_parts ORDER BY dist LIMIT {bench.K}")


def timed(cur, sql, queries, settings=()):
    """Warm-up pass, then a timed pass. Returns (median ms, p95 ms, results)."""
    for s in settings:
        cur.execute(s)
    for q in queries:
        cur.execute(sql, {"q": q})
        cur.fetchall()
    latencies, results = [], []
    for q in queries:
        t0 = time.perf_counter()
        cur.execute(sql, {"q": q})
        results.append([r[0] for r in cur.fetchall()])
        latencies.append((time.perf_counter() - t0) * 1000)
    cur.execute("RESET ALL")
    return statistics.median(latencies), bench.p95(latencies), results


def recall(results, truth):
    return statistics.mean(len(set(r) & set(t)) / bench.K for r, t in zip(results, truth))


def make_queries(base, new, rng):
    model = SentenceTransformer(bench.MODEL_NAME)
    text = model.encode([t["query"] for t in evaluate.QUERIES], normalize_embeddings=True)
    picks = np.vstack([base[rng.choice(len(base), 20, replace=False)],
                       new[rng.choice(STEP, 15, replace=False)]])
    picks = picks + rng.normal(0, 0.01, picks.shape)
    picks /= np.linalg.norm(picks, axis=1, keepdims=True)
    return [v.astype(np.float32) for v in np.vstack([text, picks])]


def rebuild(cur, build_settings, queries, truth):
    """The expensive way: one table with base + delta, HNSW over all of it."""
    cur.execute(f"DROP TABLE IF EXISTS {SCHEMA}.merged")
    t0 = time.perf_counter()
    cur.execute(f"CREATE TABLE {SCHEMA}.merged AS SELECT * FROM {SCHEMA}.base "
                f"UNION ALL SELECT * FROM {SCHEMA}.delta")
    for s in build_settings:
        cur.execute(s)
    cur.execute(f"CREATE INDEX ON {SCHEMA}.merged USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})")
    rebuild_s = time.perf_counter() - t0
    cur.execute(f"ANALYZE {SCHEMA}.merged")
    ms, _, results = timed(cur, top_sql("merged"), queries,
                           [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off"])
    cur.execute(f"DROP TABLE {SCHEMA}.merged")
    return rebuild_s, ms, recall(results, truth)


def breakeven(rows, searches_per_signup):
    """Smallest delta size at which the extra search time since the last
    rebuild (searches_per_signup searches per new student) exceeds the cost
    of rebuilding at that size. Rebuild cost is interpolated between the
    sizes where it was measured."""
    sizes = [r["delta_rows"] for r in rows if r["rebuild_s"] != ""]
    costs = [r["rebuild_s"] for r in rows if r["rebuild_s"] != ""]
    extra_total_ms, prev = 0.0, rows[0]
    for row in rows[1:]:
        extra_prev = max(prev["hybrid_ms"] - prev["fast_ms"], 0)
        extra_now = max(row["hybrid_ms"] - row["fast_ms"], 0)
        new_students = row["delta_rows"] - prev["delta_rows"]
        extra_total_ms += searches_per_signup * new_students * (extra_prev + extra_now) / 2
        rebuild_s = float(np.interp(row["delta_rows"], sizes, costs))
        if extra_total_ms / 1000 >= rebuild_s:
            return row["delta_rows"], extra_total_ms / 1000, rebuild_s
        prev = row
    return None, extra_total_ms / 1000, float(np.interp(rows[-1]["delta_rows"], sizes, costs))


def main():
    base_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    max_delta = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000
    all_vectors = np.load("data/embeddings_1m.npy", mmap_mode="r")
    base = np.array(all_vectors[:base_rows])
    new = np.array(all_vectors[base_rows:base_rows + max_delta])
    queries = make_queries(base, new, np.random.default_rng(bench.SEED))

    conn = psycopg2.connect(bench.DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    build_settings = [f"SET {s} = '{v}'" for s, v in bench.BUILD_SETTINGS.items()]

    cur.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    cur.execute(f"CREATE SCHEMA {SCHEMA}")
    for table in ("base", "delta"):
        cur.execute(f"CREATE TABLE {SCHEMA}.{table} "
                    f"(user_id INTEGER PRIMARY KEY, embedding vector({DIM}) NOT NULL)")
    copy_vectors(cur, "base", 1, base)
    cur.execute(f"VACUUM ANALYZE {SCHEMA}.base")
    for s in build_settings:
        cur.execute(s)
    print(f"building HNSW on {base_rows:,} base rows ...", flush=True)
    cur.execute(f"CREATE INDEX base_hnsw ON {SCHEMA}.base USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})")
    cur.execute("RESET ALL")

    fast_settings = [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off"]
    rows = []
    for delta_rows in range(0, max_delta + 1, STEP):
        if delta_rows:
            copy_vectors(cur, "delta", base_rows + delta_rows - STEP + 1,
                         new[delta_rows - STEP:delta_rows])
            cur.execute(f"ANALYZE {SCHEMA}.delta")

        # Exact truth over base + delta: no vector index may be used here.
        exact_sql = (f"SELECT user_id, dist FROM ((SELECT user_id, embedding <=> %(q)s AS dist "
                     f"FROM {SCHEMA}.base) UNION ALL (SELECT user_id, embedding <=> %(q)s "
                     f"FROM {SCHEMA}.delta)) everything ORDER BY dist LIMIT {bench.K}")
        exact_ms, _, truth = timed(cur, exact_sql, queries, ["SET enable_indexscan = off"])

        fast_ms, _, fast_results = timed(cur, top_sql("base"), queries, fast_settings)
        slow_ms, _, _ = timed(cur, top_sql("delta"), queries) if delta_rows else (0.0, 0.0, None)
        hybrid_ms, hybrid_p95, hybrid_results = timed(cur, HYBRID_SQL, queries, fast_settings)

        row = {"base_rows": base_rows, "delta_rows": delta_rows,
               "fast_ms": round(fast_ms, 3), "slow_ms": round(slow_ms, 3),
               "hybrid_ms": round(hybrid_ms, 3), "hybrid_p95_ms": round(hybrid_p95, 3),
               "exact_ms": round(exact_ms, 2),
               "recall_hybrid": round(recall(hybrid_results, truth), 3),
               "recall_fast_only": round(recall(fast_results, truth), 3),
               "rebuild_s": "", "rebuilt_ms": "", "recall_rebuilt": ""}
        if delta_rows % REBUILD_EVERY == 0:
            rebuild_s, rebuilt_ms, rebuilt_recall = rebuild(cur, build_settings, queries, truth)
            row.update(rebuild_s=round(rebuild_s, 1), rebuilt_ms=round(rebuilt_ms, 3),
                       recall_rebuilt=round(rebuilt_recall, 3))
        rows.append(row)
        print(f"  delta {delta_rows:6,}: fast {row['fast_ms']:6.2f} ms  slow {row['slow_ms']:6.2f} ms  "
              f"hybrid {row['hybrid_ms']:6.2f} ms  recall hybrid {row['recall_hybrid']:.3f} "
              f"(fast only {row['recall_fast_only']:.3f})"
              + (f"  rebuild {row['rebuild_s']} s -> {row['rebuilt_ms']} ms"
                 if row["rebuild_s"] != "" else ""), flush=True)

    cur.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    conn.close()

    out = bench.RESULTS_DIR / f"hybrid_breakeven_{base_rows // 1000}k.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}\n\nBreakeven (rebuild once the extra search time since the last "
          f"rebuild exceeds the rebuild cost):")
    for q in SEARCHES_PER_SIGNUP:
        size, extra_s, rebuild_s = breakeven(rows, q)
        if size is None:
            print(f"  {q:5,} searches per sign-up: not reached by {max_delta:,} new students "
                  f"(extra search time {extra_s:.1f} s < rebuild {rebuild_s:.1f} s)")
        else:
            when = (f"within the first {STEP:,} new students" if size == STEP
                    else f"after ~{size:,} new students")
            print(f"  {q:5,} searches per sign-up: rebuild {when} "
                  f"(extra search time {extra_s:.1f} s >= rebuild {rebuild_s:.1f} s)")


if __name__ == "__main__":
    main()
