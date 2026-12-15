"""
Filtered vector search: "find people like this query, but only Graduates".

Pure vector search ranks by meaning only, so a query for a PhD student in
biology also returns seasoned biologists (Yijun's observation in the manual
1M check). The fix is a SQL filter next to the vector ORDER BY:

    SELECT ... WHERE degree_level = 'Graduate'
    ORDER BY embedding <=> query LIMIT 10

With an HNSW index this has a known catch: the index scan returns the
ef_search nearest rows first and the filter runs afterwards, so a selective
filter can leave fewer than 10 results (overfiltering). pgvector 0.8 adds
iterative index scans (hnsw.iterative_scan) that keep scanning until enough
rows pass the filter.

Filters go from 100% of rows down to ~0.02%. For each filter and both storage
designs (filter column in the same row as the vector = users_inline, or in a
separate users table joined to user_embeddings) we run:

  exact            no vector index: the true filtered top 10
  hnsw             HNSW, iterative scan off (pgvector default)
  hnsw strict      HNSW, iterative_scan = strict_order
  hnsw relaxed     HNSW, iterative_scan = relaxed_order
  planner          B-tree indexes on the filter columns added, iterative scan
                   relaxed, planner picks the plan (HNSW or B-tree + exact sort)

Metrics: rows returned (out of 10), share of queries with fewer than 10,
recall@10 against `exact`, median and p95 latency, plan used.

Usage: python 14_filtered_search.py [1m|100k]   (default 1m)
Output: results/filtered_search_<label>.csv, results/filtered_example_<label>.md
"""

import csv
import importlib
import statistics
import sys
import time

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

bench = importlib.import_module("06_benchmark")
evaluate = importlib.import_module("04_evaluate")

EF_SEARCH = 100
N_PROFILE_QUERIES = 12
EXTRA_TEXT = ["PhD student in biology", "graduate researcher in molecular biology",
              "young data scientist with a master's degree"]
FILTERS = [
    ("none", "TRUE"),
    ("Bachelor", "degree_level = 'Bachelor'"),
    ("Graduate", "degree_level = 'Graduate'"),
    ("Graduate, age < 30", "degree_level = 'Graduate' AND age < 30"),
    ("state WY", "home_state = 'WY'"),
    ("Graduate, state WY", "degree_level = 'Graduate' AND home_state = 'WY'"),
]
MODES = {
    "exact": ["SET enable_indexscan = off"],
    "hnsw": [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off",
             "SET hnsw.iterative_scan = off"],
    "hnsw strict": [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off",
                    "SET hnsw.iterative_scan = strict_order"],
    "hnsw relaxed": [f"SET hnsw.ef_search = {EF_SEARCH}", "SET enable_seqscan = off",
                     "SET hnsw.iterative_scan = relaxed_order"],
}
PLANNER = [f"SET hnsw.ef_search = {EF_SEARCH}", "SET hnsw.iterative_scan = relaxed_order"]
FIELDS = ["rows", "design", "filter", "selectivity_pct", "mode", "avg_returned",
          "pct_queries_short", "recall", "median_ms", "p95_ms", "plan"]


def sql(design, where):
    # The outer ORDER BY re-sorts relaxed_order results; it is a no-op otherwise.
    if design == "inline":
        inner = (f"SELECT id AS user_id, embedding <=> %(q)s AS dist FROM {{s}}.users_inline "
                 f"WHERE {where} ORDER BY embedding <=> %(q)s LIMIT {bench.K}")
    else:
        inner = (f"SELECT e.user_id, e.embedding <=> %(q)s AS dist FROM {{s}}.user_embeddings e "
                 f"JOIN {{s}}.users u ON u.id = e.user_id "
                 f"WHERE {where} ORDER BY e.embedding <=> %(q)s LIMIT {bench.K}")
    return f"SELECT user_id, dist FROM ({inner}) t ORDER BY dist"


def plan_kind(cur, query_sql, q):
    cur.execute("EXPLAIN " + query_sql, {"q": q})
    plan = "\n".join(r[0] for r in cur.fetchall())
    if "_hnsw" in plan:
        return "hnsw"
    if "filt_inline_deg" in plan or "filt_inline_state" in plan or "filt_users_" in plan:
        return "btree + sort"
    return "exact scan"


def run(cur, query_sql, queries, settings):
    for s in settings:
        cur.execute(s)
    for q in queries:                           # warm-up: one full pass
        cur.execute(query_sql, {"q": q})
        cur.fetchall()
    latencies, results = [], []
    for q in queries:
        t0 = time.perf_counter()
        cur.execute(query_sql, {"q": q})
        results.append([r[0] for r in cur.fetchall()])
        latencies.append((time.perf_counter() - t0) * 1000)
    plan = plan_kind(cur, query_sql, queries[0])
    cur.execute("RESET ALL")
    return latencies, results, plan


def recall(results, truth):
    scores = [len(set(r) & set(t)) / min(bench.K, len(t)) for r, t in zip(results, truth) if t]
    return statistics.mean(scores) if scores else float("nan")


def make_queries(cur, schema):
    model = SentenceTransformer(bench.MODEL_NAME)
    texts = [t["query"] for t in evaluate.QUERIES] + EXTRA_TEXT
    vecs = list(model.encode(texts, normalize_embeddings=True).astype(np.float32))
    rng = np.random.default_rng(bench.SEED)
    cur.execute(f"SELECT max(user_id) FROM {schema}.user_embeddings")
    ids = rng.choice(cur.fetchone()[0], N_PROFILE_QUERIES, replace=False) + 1
    for i in ids:
        cur.execute(f"SELECT embedding FROM {schema}.user_embeddings WHERE user_id = %s", (int(i),))
        v = np.asarray(cur.fetchone()[0].to_numpy(), dtype=np.float32) + rng.normal(0, 0.01, 384)
        vecs.append((v / np.linalg.norm(v)).astype(np.float32))
    return texts, vecs


def example(cur, schema, model_vec, label):
    """Top 5 for 'PhD student in biology' without and with the Graduate filter."""
    lines = [f"# Filtered search example ({label})\n",
             "Query: **PhD student in biology**, exact search.\n"]
    for title, where in [("No filter", "TRUE"), ("WHERE degree_level = 'Graduate'", "degree_level = 'Graduate'")]:
        cur.execute("SET enable_indexscan = off")
        cur.execute(f"SELECT field, degree_level, age, round((embedding <=> %(q)s)::numeric, 3) "
                    f"FROM {schema}.users_inline WHERE {where} "
                    f"ORDER BY embedding <=> %(q)s LIMIT 5", {"q": model_vec})
        lines += [f"\n## {title}\n", "| # | Field | Degree | Age | Distance |", "|---|---|---|---|---|"]
        lines += [f"| {i} | {f} | {d} | {a} | {dist} |" for i, (f, d, a, dist) in enumerate(cur.fetchall(), 1)]
        cur.execute("RESET ALL")
    return "\n".join(lines) + "\n"


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "1m"
    schema = f"bench_{label}"
    conn = psycopg2.connect(bench.DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()

    cur.execute(f"SELECT count(*) FROM {schema}.users")
    n_rows = cur.fetchone()[0]
    texts, queries = make_queries(cur, schema)
    print(f"{schema}: {n_rows:,} rows, {len(queries)} queries", flush=True)

    # Start clean: no leftover vector or B-tree indexes from earlier runs.
    for idx in ["filt_inline_hnsw", "filt_sep_hnsw", "filt_inline_deg", "filt_inline_state",
                "filt_users_deg", "filt_users_state", "bench_hnsw_idx", "bench_ivfflat_idx"]:
        cur.execute(f"DROP INDEX IF EXISTS {schema}.{idx}")

    selectivity = {}
    for name, where in FILTERS:
        cur.execute(f"SELECT count(*) FROM {schema}.users WHERE {where}")
        selectivity[name] = 100 * cur.fetchone()[0] / n_rows

    rows_out = []

    def record(design, fname, mode, lat, res, truth, plan):
        row = {"rows": n_rows, "design": design, "filter": fname,
               "selectivity_pct": round(selectivity[fname], 3), "mode": mode,
               "avg_returned": round(statistics.mean(len(r) for r in res), 2),
               "pct_queries_short": round(100 * sum(len(r) < bench.K for r in res) / len(res), 1),
               "recall": round(recall(res, truth), 3),
               "median_ms": round(statistics.median(lat), 2),
               "p95_ms": round(bench.p95(lat), 2), "plan": plan}
        rows_out.append(row)
        print(f"  {design:8s} {fname:20s} {mode:13s} returned {row['avg_returned']:5.2f}  "
              f"short {row['pct_queries_short']:5.1f}%  recall {row['recall']:.3f}  "
              f"median {row['median_ms']:8.2f} ms  [{plan}]", flush=True)

    # Exact truth first (no vector indexes exist yet).
    truth = {}
    for design in ("inline", "separate"):
        for fname, where in FILTERS:
            q_sql = sql(design, where).format(s=schema)
            lat, res, plan = run(cur, q_sql, queries, MODES["exact"])
            truth[(design, fname)] = res
            record(design, fname, "exact", lat, res, res, plan)

    for s in bench.BUILD_SETTINGS.items():
        cur.execute(f"SET {s[0]} = '{s[1]}'")
    for name, table in [("filt_inline_hnsw", "users_inline"), ("filt_sep_hnsw", "user_embeddings")]:
        print(f"building {name} ...", flush=True)
        t0 = time.perf_counter()
        cur.execute(f"CREATE INDEX {name} ON {schema}.{table} USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})")
        print(f"  {time.perf_counter() - t0:.0f} s", flush=True)
    cur.execute("RESET ALL")

    for design in ("inline", "separate"):
        for fname, where in FILTERS:
            q_sql = sql(design, where).format(s=schema)
            for mode in ("hnsw", "hnsw strict", "hnsw relaxed"):
                lat, res, plan = run(cur, q_sql, queries, MODES[mode])
                record(design, fname, mode, lat, res, truth[(design, fname)], plan)

    # Planner's own choice once ordinary B-tree indexes on the filter columns exist.
    cur.execute(f"CREATE INDEX filt_inline_deg ON {schema}.users_inline (degree_level, home_state)")
    cur.execute(f"CREATE INDEX filt_inline_state ON {schema}.users_inline (home_state)")
    cur.execute(f"CREATE INDEX filt_users_deg ON {schema}.users (degree_level, home_state)")
    cur.execute(f"CREATE INDEX filt_users_state ON {schema}.users (home_state)")
    cur.execute(f"ANALYZE {schema}.users_inline")
    cur.execute(f"ANALYZE {schema}.users")
    for design in ("inline", "separate"):
        for fname, where in FILTERS:
            q_sql = sql(design, where).format(s=schema)
            lat, res, plan = run(cur, q_sql, queries, PLANNER)
            record(design, fname, "planner", lat, res, truth[(design, fname)], plan)

    ex = example(cur, schema, queries[len(evaluate.QUERIES)], label)
    for idx in ["filt_inline_hnsw", "filt_sep_hnsw", "filt_inline_deg", "filt_inline_state",
                "filt_users_deg", "filt_users_state"]:
        cur.execute(f"DROP INDEX IF EXISTS {schema}.{idx}")
    conn.close()

    out = bench.RESULTS_DIR / f"filtered_search_{label}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    (bench.RESULTS_DIR / f"filtered_example_{label}.md").write_text(ex)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
