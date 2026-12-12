"""
Benchmark vector indexes on both schema designs built by build_data.py.

For each dataset size n, each design (inline / separate) and each index
configuration (none, HNSW, IVFFlat with several search settings) it records:
  - index build time and index size (pg_relation_size)
  - table size without indexes
  - query execution time from EXPLAIN (ANALYZE, FORMAT JSON), median of REPS runs
  - whether the planner actually used the vector index. Each index setting is
    run twice: with the planner's own choice ("planner") and with sequential
    scans disabled ("forced"), because at high ef_search / probes the planner
    often prefers a sequential scan and the index is never exercised.
  - recall@K against the exact (sequential scan) top-K, plus a distance ratio
    (mean distance of returned top-K / mean distance of exact top-K). Recall
    penalises returning an equally close neighbour; the ratio shows how much
    worse the returned matches really are (1.0 = as good as exact).

Usage: python bench/run_benchmark.py 3000 100000
Writes bench/results/results_<n>.csv
"""

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

from queries import QUERIES

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"
K = 10
REPS = 5
RESULTS = Path(__file__).parent / "results"

HNSW_BUILD = {"m": 16, "ef_construction": 64}
HNSW_EF_SEARCH = [40, 100, 200]


def ivf_lists(n: int) -> int:
    # pgvector guidance: rows / 1000 up to 1M rows, sqrt(rows) above.
    return max(10, n // 1000 if n <= 1_000_000 else int(n ** 0.5))


def ivf_probes(lists: int) -> list[int]:
    return sorted({1, 10, max(10, lists // 5)})


def design_sql(design: str, n: int) -> tuple[str, str]:
    """Return (table holding the vector, top-K query) for a design."""
    if design == "inline":
        table = f"bench_inline_{n}"
        query = f"""
            SELECT id, name, field FROM {table}
            ORDER BY embedding <=> %s LIMIT {K}"""
    else:
        table = f"bench_emb_{n}"
        query = f"""
            SELECT u.id, u.name, u.field
            FROM (SELECT user_id, embedding <=> %s AS dist FROM {table}
                  ORDER BY dist LIMIT {K}) e
            JOIN bench_users_{n} u ON u.id = e.user_id
            ORDER BY e.dist"""
    return table, query


def plan_uses_index(plan: dict) -> bool:
    if "Index Name" in plan and plan["Index Name"].endswith("_vec_idx"):
        return True
    return any(plan_uses_index(p) for p in plan.get("Plans", []))


def run_queries(cur, query, qvecs, truth, n):
    times, recalls, ratios, used = [], [], [], []
    for qv, (gt, gt_dist) in zip(qvecs, truth):
        cur.execute(query, (qv,))
        ids = [r[0] for r in cur.fetchall()]
        recalls.append(len(set(ids) & gt) / K)
        cur.execute(f"SELECT avg(embedding <=> %s) FROM bench_inline_{n} WHERE id = ANY(%s)", (qv, ids))
        ratios.append(cur.fetchone()[0] / gt_dist)
        runs = []
        for _ in range(REPS):
            cur.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + query, (qv,))
            plan = cur.fetchone()[0][0]
            runs.append(plan["Execution Time"])
        times.append(statistics.median(runs))
        used.append(plan_uses_index(plan["Plan"]))
    return {
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(sorted(times)[int(0.95 * (len(times) - 1))], 3),
        "recall_at_10": round(statistics.mean(recalls), 4),
        "dist_ratio": round(statistics.mean(ratios), 4),
        "index_used": f"{sum(used)}/{len(used)}",
    }


def ground_truth(cur, n, qvecs):
    cur.execute("SET enable_indexscan = off")
    truth = []
    for qv in qvecs:
        cur.execute(f"SELECT id, embedding <=> %s FROM bench_inline_{n} ORDER BY 2 LIMIT {K}", (qv,))
        res = cur.fetchall()
        truth.append(({r[0] for r in res}, statistics.mean(r[1] for r in res)))
    cur.execute("RESET enable_indexscan")
    return truth


def bench(conn, n, qvecs):
    cur = conn.cursor()
    cur.execute("SET maintenance_work_mem = '1GB'")
    cur.execute("SET max_parallel_maintenance_workers = 7")
    truth = ground_truth(cur, n, qvecs)
    rows = []

    for design in ("inline", "separate"):
        table, query = design_sql(design, n)
        idx = f"{table}_vec_idx"
        cur.execute(f"DROP INDEX IF EXISTS {idx}")
        cur.execute("SELECT pg_relation_size(%s), pg_total_relation_size(%s)", (table, table))
        heap_bytes, total_bytes = cur.fetchone()
        if design == "separate":
            cur.execute("SELECT pg_total_relation_size(%s)", (f"bench_users_{n}",))
            total_bytes += cur.fetchone()[0]
        base = {"n": n, "design": design, "table_mb": round(total_bytes / 2**20, 1)}

        print(f"[n={n:,} {design}] no index")
        rows.append({**base, "index": "none", "params": "", "search_param": "", "mode": "planner",
                     "build_s": 0, "index_mb": 0, **run_queries(cur, query, qvecs, truth, n)})

        configs = [
            ("hnsw", f"WITH (m = {HNSW_BUILD['m']}, ef_construction = {HNSW_BUILD['ef_construction']})",
             f"m={HNSW_BUILD['m']},ef_construction={HNSW_BUILD['ef_construction']}",
             [("hnsw.ef_search", v) for v in HNSW_EF_SEARCH]),
            ("ivfflat", f"WITH (lists = {ivf_lists(n)})", f"lists={ivf_lists(n)}",
             [("ivfflat.probes", v) for v in ivf_probes(ivf_lists(n))]),
        ]
        for method, with_clause, params, search_settings in configs:
            print(f"[n={n:,} {design}] building {method} {params}")
            t0 = time.time()
            cur.execute(f"CREATE INDEX {idx} ON {table} USING {method} (embedding vector_cosine_ops) {with_clause}")
            conn.commit()
            build_s = round(time.time() - t0, 2)
            cur.execute("SELECT pg_relation_size(%s)", (idx,))
            index_mb = round(cur.fetchone()[0] / 2**20, 1)
            for setting, value in search_settings:
                cur.execute(f"SET {setting} = {value}")
                for mode in ("planner", "forced"):
                    print(f"    {setting}={value} ({mode})")
                    if mode == "forced":
                        cur.execute("SET enable_seqscan = off")
                    rows.append({**base, "index": method, "params": params,
                                 "search_param": f"{setting.split('.')[1]}={value}", "mode": mode,
                                 "build_s": build_s, "index_mb": index_mb,
                                 **run_queries(cur, query, qvecs, truth, n)})
                    cur.execute("RESET enable_seqscan")
                cur.execute(f"RESET {setting}")
            cur.execute(f"DROP INDEX {idx}")
            conn.commit()
    return rows


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    qvecs = list(model.encode(QUERIES, normalize_embeddings=True))
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    RESULTS.mkdir(exist_ok=True)
    for arg in sys.argv[1:] or ["3000"]:
        n = int(arg)
        rows = bench(conn, n, qvecs)
        out = RESULTS / f"results_{n}.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out}")
        print(json.dumps(rows, indent=1))
    conn.close()
