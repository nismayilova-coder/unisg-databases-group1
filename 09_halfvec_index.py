"""
Half-precision HNSW index vs the normal one (Uber's "shrink the index" idea:
they cut their OpenSearch index from 11 TB to 4 TB by dropping stored data).

pgvector can index `embedding::halfvec(384)`: 2 bytes per dimension instead
of 4. The table keeps its full-precision vectors; only the index is smaller.
Queries must use the same expression to hit the index.

On bench_<size>.user_embeddings (separate design) this builds each index once
and measures build time, index size, latency and recall@10 at several
hnsw.ef_search values, with the exact full-precision top 10 as the truth.
Same queries as 06_benchmark.py.

Usage: python 09_halfvec_index.py [100k]   (default: 100k)
Output: results/halfvec_<size>.csv
"""

import csv
import importlib
import statistics
import sys
import time

import psycopg2
from pgvector.psycopg2 import register_vector

bench = importlib.import_module("06_benchmark")

EF_SEARCH = [40, 100, 200]
FIELDS = ["size", "precision", "ef_search", "build_s", "index_mb", "median_ms",
          "p95_ms", "recall_at_10"]

VARIANTS = {
    "float32 (vector)": ("embedding vector_cosine_ops", "embedding <=> %(q)s"),
    "float16 (halfvec)": ("(embedding::halfvec(384)) halfvec_cosine_ops",
                          "embedding::halfvec(384) <=> %(q)s::halfvec(384)"),
}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "100k"
    rows = bench.SIZES[label]
    schema = f"bench_{label}"
    conn = psycopg2.connect(bench.DB_DSN)
    register_vector(conn)
    cur = conn.cursor()

    # A leftover index from an interrupted run would make the "exact" truth
    # query below use it and return approximate results.
    cur.execute(f"DROP INDEX IF EXISTS {schema}.halfvec_bench_idx")
    conn.commit()

    queries = bench.make_queries(cur, schema, rows)
    exact_sql = bench.query_sql(schema, "separate")
    _, truth = bench.run_queries(cur, exact_sql, queries)

    for setting, value in bench.BUILD_SETTINGS.items():
        cur.execute(f"SET {setting} = '{value}'")

    with open(bench.RESULTS_DIR / f"halfvec_{label}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for precision, (target, distance) in VARIANTS.items():
            cur.execute(f"DROP INDEX IF EXISTS {schema}.halfvec_bench_idx")
            print(f"building HNSW on {precision} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            cur.execute(f"""
                CREATE INDEX halfvec_bench_idx ON {schema}.user_embeddings
                USING hnsw ({target})
                WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})""")
            conn.commit()
            build_s = round(time.perf_counter() - t0, 1)
            index_mb = bench.mb(cur, f"{schema}.halfvec_bench_idx")
            print(f"{build_s}s, {index_mb} MB")

            sql = f"""
                SELECT user_id, {distance} AS dist
                FROM {schema}.user_embeddings
                ORDER BY {distance}
                LIMIT {bench.K}"""
            cur.execute("SET enable_seqscan = off")
            for ef in EF_SEARCH:
                cur.execute(f"SET hnsw.ef_search = {ef}")
                latencies, results = bench.run_queries(cur, sql, queries)
                row = {"size": label, "precision": precision, "ef_search": ef,
                       "build_s": build_s, "index_mb": index_mb,
                       "median_ms": round(statistics.median(latencies), 2),
                       "p95_ms": round(bench.p95(latencies), 2),
                       "recall_at_10": round(bench.recall(results, truth), 3)}
                writer.writerow(row)
                print(f"  ef_search={ef:<4} median {row['median_ms']:6.2f} ms  "
                      f"p95 {row['p95_ms']:6.2f} ms  recall {row['recall_at_10']:.3f}")
            cur.execute("RESET enable_seqscan")

            cur.execute(f"EXPLAIN {sql}", {"q": queries[0]})
            if "halfvec_bench_idx" not in "\n".join(r[0] for r in cur.fetchall()):
                print("  WARNING: index not used")
            cur.execute(f"DROP INDEX {schema}.halfvec_bench_idx")
            conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
