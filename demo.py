"""
Live demo for the Storage & Indexing presentation (about 5 minutes).

Runs on the 1M real-text profiles (schema bench_1m) and pauses after each
step, so you can explain what the audience sees. Press Enter to go on.

  1. Two storage designs and their size on disk
  2. Exact search (no index): separate table vs inline table
  3. HNSW index search: speed, plan and recall
  4. Filters: HNSW loses rows unless iterative scan is on
  5. A new student is searchable immediately (rolled back afterwards)

Needs: the Docker database running, and an HNSW index on
bench_1m.user_embeddings (see DEMO.md). Nothing is changed permanently.

Run:  python3 demo.py              (pauses between steps)
      python3 demo.py --no-pause   (runs straight through)
"""

import os
import re
import sys
import time
import warnings

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is already downloaded
warnings.filterwarnings("ignore")

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"
QUERY = "PhD student in biology"


NO_PAUSE = "--no-pause" in sys.argv


def pause(next_step):
    if NO_PAUSE:
        print(f"\n>>> {next_step}")
    else:
        input(f"\n[Enter] -> {next_step} ")


def title(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def timed(cur, sql, params=()):
    start = time.perf_counter()
    cur.execute(sql, params)
    rows = cur.fetchall()
    return rows, (time.perf_counter() - start) * 1000


def plan(cur, sql, params=()):
    """First lines of EXPLAIN, to show which access path Postgres picked."""
    cur.execute("EXPLAIN " + sql, params)
    for (line,) in cur.fetchall()[:4]:
        line = re.sub(r"'\[[^\]]*\]'::vector", "<query vector>", line)
        print("   " + line)


def show_people(cur, ids, n=5):
    cur.execute(
        "SELECT id, name, field, degree_level, age FROM bench_1m.users WHERE id = ANY(%s)",
        (list(ids[:n]),),
    )
    by_id = {r[0]: r for r in cur.fetchall()}
    for i, pid in enumerate(ids[:n], 1):
        _, name, field, degree, age = by_id[pid]
        print(f"   {i}. {name:24.24s} {field:32.32s} {degree:12.12s} age {age}")


def main():
    print("Loading the embedding model ...")
    model = SentenceTransformer(MODEL_NAME)
    conn = psycopg2.connect(DB_DSN)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    qvec = model.encode(QUERY)
    print(f'Query for the whole demo: "{QUERY}"')

    # ------------------------------------------------------------------ 1
    pause("Step 1: the two storage designs")
    title("STEP 1 - Two ways to store the same 1,000,000 vectors")
    cur.execute("""
        SELECT c.relname,
               pg_size_pretty(pg_relation_size(c.oid)) AS main_table,
               pg_size_pretty(COALESCE(pg_relation_size(c.reltoastrelid), 0)) AS toast,
               pg_size_pretty(pg_total_relation_size(c.oid)) AS total
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'bench_1m'
          AND c.relname IN ('users_inline', 'users', 'user_embeddings')
        ORDER BY c.relname""")
    print(f"   {'table':18s} {'main':>10s} {'TOAST':>10s} {'total (+indexes)':>18s}")
    for name, main_, toast, total in cur.fetchall():
        print(f"   {name:18s} {main_:>10s} {toast:>10s} {total:>18s}")
    print("\n   users_inline    = A, vector inside the profile row (rows ~4.9 KB -> TOAST)")
    print("   user_embeddings = B, only (user_id, vector), joined to users when needed")

    # ------------------------------------------------------------------ 2
    pause("Step 2: exact search without an index")
    title("STEP 2 - Exact search (no index): compare with every row")
    cur.execute("SET enable_indexscan = off")
    exact_sql = {
        "inline   (A)": "SELECT id FROM bench_1m.users_inline ORDER BY embedding <=> %s LIMIT 10",
        "separate (B)": "SELECT user_id FROM bench_1m.user_embeddings ORDER BY embedding <=> %s LIMIT 10",
    }
    exact_ids = None
    for label, sql in exact_sql.items():
        timed(cur, sql, (qvec,))                 # warm-up run
        rows, ms = timed(cur, sql, (qvec,))
        print(f"   {label}: {ms:8.0f} ms")
        exact_ids = [r[0] for r in rows]
    print("\n   Plan (separate):")
    plan(cur, exact_sql["separate (B)"], (qvec,))
    cur.execute("RESET enable_indexscan")
    print("\n   These 10 are the TRUE nearest profiles. We use them to score the index.")

    # ------------------------------------------------------------------ 3
    pause("Step 3: the same search with the HNSW index")
    title("STEP 3 - HNSW index on the separate table")
    hnsw_sql = "SELECT user_id FROM bench_1m.user_embeddings ORDER BY embedding <=> %s LIMIT 10"
    for ef in (40, 100):
        cur.execute(f"SET hnsw.ef_search = {ef}")
        timed(cur, hnsw_sql, (qvec,))            # warm-up run
        rows, ms = timed(cur, hnsw_sql, (qvec,))
        ids = [r[0] for r in rows]
        recall = len(set(ids) & set(exact_ids)) / 10
        default = " (default)" if ef == 40 else ""
        print(f"   ef_search {ef:3d}{default:10s}: {ms:6.1f} ms   recall@10 = {recall:.1f}")
    print("\n   Plan:")
    plan(cur, hnsw_sql, (qvec,))
    print("\n   Top 5 people (no filter):")
    show_people(cur, ids)
    print("\n   The topic is right, but the level is not: no filter on degree.")

    # ------------------------------------------------------------------ 4
    pause("Step 4: add a filter (young graduates only)")
    title("STEP 4 - Filter: graduates under 30 (about 0.9% of profiles)")
    filt_sql = """
        SELECT e.user_id FROM bench_1m.user_embeddings e
        JOIN bench_1m.users u ON u.id = e.user_id
        WHERE u.degree_level = 'Graduate' AND u.age < 30
        ORDER BY e.embedding <=> %s LIMIT 10"""
    cur.execute("SET hnsw.ef_search = 100")
    cur.execute("SET enable_seqscan = off")      # make sure the HNSW path is used
    for mode in ("off", "relaxed_order"):
        cur.execute(f"SET hnsw.iterative_scan = {mode}")
        timed(cur, filt_sql, (qvec,))
        rows, ms = timed(cur, filt_sql, (qvec,))
        label = "iterative scan OFF (default)" if mode == "off" else "iterative scan ON"
        print(f"   {label:30s}: {len(rows):2d} of 10 results   {ms:6.1f} ms")
        ids = [r[0] for r in rows]
    print("\n   Top 5 people with the filter and iterative scan on:")
    show_people(cur, ids)
    cur.execute("RESET ALL")

    # ------------------------------------------------------------------ 5
    pause("Step 5: a new student signs up")
    title("STEP 5 - New student: insert into the HNSW index, search at once")
    conn.autocommit = False
    new_text = "Marine biology PhD student researching coral reef microbes and bleaching"
    new_vec = model.encode(new_text)
    search_text = "coral reef microbiology"
    search_vec = model.encode(search_text)
    cur.execute("SET hnsw.ef_search = 100")
    for vec in (new_vec, search_vec):             # warm-up: load this part of the index
        timed(cur, hnsw_sql, (vec,))
    cur.execute("SELECT max(id) + 1 FROM bench_1m.users")
    new_id = cur.fetchone()[0]
    start = time.perf_counter()
    cur.execute(
        "INSERT INTO bench_1m.users (id, name, about, skills, field, degree_level, age) "
        "VALUES (%s, 'Demo Student', %s, ARRAY['marine biology', 'microbiology'], "
        "'Marine Biology', 'Graduate', 27)",
        (new_id, new_text))
    cur.execute("INSERT INTO bench_1m.user_embeddings (user_id, embedding) VALUES (%s, %s)",
                (new_id, new_vec))
    insert_ms = (time.perf_counter() - start) * 1000
    print(f'   New profile: "{new_text}"')
    print(f"   Insert (profile + vector, HNSW updated): {insert_ms:.1f} ms")

    rows, ms = timed(cur, hnsw_sql, (search_vec,))
    ids = [r[0] for r in rows]
    rank = ids.index(new_id) + 1 if new_id in ids else None
    print(f'   Search "{search_text}": {ms:.1f} ms -> new student at rank {rank}')
    conn.rollback()                               # leave the data as it was
    print("   (Rolled back: the demo student is removed again.)")

    title("END OF DEMO")
    conn.close()


if __name__ == "__main__":
    main()
