"""
Manual check of what an approximate index misses, on bench_1m.

For a few example queries (the five shown on our slides) it lists the exact
top 10 (full scan, no index) next to what HNSW returns at ef_search 40 and
100, so we can read the profiles and judge whether the people HNSW misses
were clearly better matches or about as good as the ones it returned instead.

Writes results/inspect_matches_1m.md.

Usage: python 11_inspect_matches.py
"""

import importlib
import time

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

bench = importlib.import_module("06_benchmark")

SCHEMA = "bench_1m"
EF_SEARCH = [40, 100]
QUERIES = [
    "someone who knows machine learning and worked on chatbots",
    "natural language processing research",
    "UX researcher who runs usability studies",
    "climate change, GIS and environmental fieldwork",
    "startup founder looking for a technical co-founder",
]
OUT_FILE = bench.RESULTS_DIR / "inspect_matches_1m.md"

TOP_SQL = f"""
    SELECT nn.user_id, 1 - nn.dist AS similarity, u.field, u.about
    FROM (
        SELECT user_id, embedding <=> %(q)s AS dist
        FROM {SCHEMA}.user_embeddings
        ORDER BY embedding <=> %(q)s
        LIMIT {bench.K}
    ) nn
    JOIN {SCHEMA}.users u ON u.id = nn.user_id
    ORDER BY nn.dist"""


def short(text, n=110):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main():
    conn = psycopg2.connect(bench.DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    cur.execute(f"DROP INDEX IF EXISTS {SCHEMA}.inspect_hnsw_idx")

    model = SentenceTransformer(bench.MODEL_NAME)
    vectors = model.encode(QUERIES, normalize_embeddings=True)

    print("exact search (full scan) ...")
    exact = []
    for v in vectors:
        cur.execute(TOP_SQL, {"q": v})
        exact.append(cur.fetchall())

    for setting, value in bench.BUILD_SETTINGS.items():
        cur.execute(f"SET {setting} = '{value}'")
    print("building HNSW (m=16, ef_construction=64) ...", flush=True)
    t0 = time.perf_counter()
    cur.execute(f"""
        CREATE INDEX inspect_hnsw_idx ON {SCHEMA}.user_embeddings
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = {bench.HNSW_M}, ef_construction = {bench.HNSW_EF_CONSTRUCTION})""")
    print(f"  {time.perf_counter() - t0:.0f}s")

    approx = {}
    cur.execute("SET enable_seqscan = off")
    for ef in EF_SEARCH:
        cur.execute(f"SET hnsw.ef_search = {ef}")
        approx[ef] = []
        for v in vectors:
            cur.execute(TOP_SQL, {"q": v})
            approx[ef].append(cur.fetchall())
    cur.execute(f"DROP INDEX {SCHEMA}.inspect_hnsw_idx")
    conn.close()

    lines = ["# What HNSW misses at 1M distinct profiles",
             "",
             "Exact top 10 (full scan) vs HNSW (`m=16, ef_construction=64`) at "
             "`ef_search` 40 and 100. ✓ = HNSW also returned this profile, "
             "✗ = missed. Similarity is cosine similarity (1 = same meaning).",
             ""]
    summary = []
    for i, query in enumerate(QUERIES):
        truth = exact[i]
        truth_ids = {r[0] for r in truth}
        lines += [f"## {i + 1}. \"{query}\"", "",
                  "| # | Similarity | ef=40 | ef=100 | Field | Bio |",
                  "|---|---|---|---|---|---|"]
        found = {ef: {r[0] for r in approx[ef][i]} for ef in EF_SEARCH}
        for rank, (uid, sim, field, about) in enumerate(truth, 1):
            marks = ["✓" if uid in found[ef] else "✗" for ef in EF_SEARCH]
            lines.append(f"| {rank} | {sim:.3f} | {marks[0]} | {marks[1]} | {field} | "
                         f"{short(about)} |")
        for ef in EF_SEARCH:
            extra = [r for r in approx[ef][i] if r[0] not in truth_ids]
            recall = 1 - len(extra) / bench.K
            summary.append((i + 1, ef, recall, truth[-1][1],
                            max((r[1] for r in extra), default=None)))
            if extra:
                lines += ["", f"Returned instead at ef_search={ef} (not in the exact top 10):",
                          ""]
                lines += [f"- {sim:.3f} · {field} · {short(about)}"
                          for _, sim, field, about in extra]
        lines.append("")

    lines += ["## Summary", "",
              "| Query | ef_search | Recall@10 | 10th exact similarity | Best replacement similarity |",
              "|---|---|---|---|---|"]
    for q, ef, recall, tenth, best in summary:
        best_s = f"{best:.3f}" if best is not None else "-"
        lines.append(f"| {q} | {ef} | {recall:.1f} | {tenth:.3f} | {best_s} |")
    OUT_FILE.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
