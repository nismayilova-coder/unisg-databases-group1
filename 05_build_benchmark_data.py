"""
Builds the benchmark datasets for the Storage & Indexing comparison.

For each size (3k, 100k, 1M rows) a schema `bench_<label>` holds the same data
in two storage designs:

  inline:   users_inline(id, name, about, ..., embedding)   one wide table
  separate: users(id, name, about, ...)                      profile columns
            user_embeddings(user_id -> users.id, embedding)  vectors only

Rows are the first N profiles of data/profiles_1m.parquet (Nemotron personas,
built by 07_build_profiles.py; ids are already shuffled, so the first N are a
random sample) with their real embeddings from data/embeddings_1m.npy
(08_embed_profiles.py). Every row is a different text, so every size is real
data and the sizes differ only in how many rows they hold.

The `details` column (~2,000 chars) makes rows wide on purpose: together with
the 1.5 KB vector an inline row is well past Postgres's ~2 KB TOAST threshold,
which is part of what the inline vs separate comparison measures.

No indexes are built here (apart from primary keys); 06_benchmark.py builds
and drops HNSW / IVFFlat indexes itself so each can be measured on its own.

Usage: python 05_build_benchmark_data.py [3k 100k 1m]   (default: all sizes)
"""

import csv
import io
import sys
import time

import numpy as np
import psycopg2
import pyarrow.parquet as pq

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
PROFILES_FILE = "data/profiles_1m.parquet"
EMBEDDINGS_FILE = "data/embeddings_1m.npy"
DONE_FILE = "data/embeddings_done.txt"
SIZES = {"3k": 3_000, "100k": 100_000, "1m": 1_000_000}
DIM = 384
COPY_BATCH = 50_000

PROFILE_COLUMNS = """
    id INTEGER PRIMARY KEY,
    name TEXT,
    about TEXT NOT NULL,
    details TEXT,
    field TEXT,
    skills TEXT[] NOT NULL DEFAULT '{}',
    degree_level TEXT,
    age INTEGER,
    gender TEXT,
    home_state TEXT,
    home_city TEXT,
    career_goal TEXT
"""
COLUMNS = ["id", "name", "about", "details", "field", "skills", "degree_level",
           "age", "gender", "home_state", "home_city", "career_goal"]


def pg_array(items):
    """Python list -> Postgres array literal, e.g. {"a b","c"}."""
    quoted = ('"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"' for s in items)
    return "{" + ",".join(quoted) + "}"


def pg_vector(vec):
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def batches(n):
    """Yield (rows as lists of column values, vector literals), COPY_BATCH at a time."""
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")
    done = 0
    for batch in pq.ParquetFile(PROFILES_FILE).iter_batches(batch_size=COPY_BATCH,
                                                            columns=COLUMNS):
        rows = batch.to_pylist()[: n - done]
        ids = [r["id"] for r in rows]
        assert ids == list(range(done + 1, done + len(rows) + 1)), "expected ids 1..N in order"
        vectors = [pg_vector(v) for v in embeddings[done:done + len(rows)]]
        yield [[r[c] if c != "skills" else pg_array(r[c]) for c in COLUMNS] for r in rows], vectors
        done += len(rows)
        if done >= n:
            return


def copy_rows(cur, table, columns, rows):
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    buf.seek(0)
    cur.copy_expert(f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv)", buf)


def build(conn, label, n):
    schema = f"bench_{label}"
    cur = conn.cursor()
    print(f"\n[{schema}] building {n:,} rows")
    t0 = time.perf_counter()

    cur.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    cur.execute(f"CREATE SCHEMA {schema}")
    cur.execute(f"CREATE TABLE {schema}.users_inline ({PROFILE_COLUMNS}, embedding vector({DIM}))")
    cur.execute(f"CREATE TABLE {schema}.users ({PROFILE_COLUMNS})")
    cur.execute(f"""
        CREATE TABLE {schema}.user_embeddings (
            user_id INTEGER PRIMARY KEY REFERENCES {schema}.users (id),
            embedding vector({DIM}) NOT NULL
        )""")

    loaded = 0
    for rows, vectors in batches(n):
        copy_rows(cur, f"{schema}.users", COLUMNS, rows)
        copy_rows(cur, f"{schema}.users_inline", COLUMNS + ["embedding"],
                  [row + [vec] for row, vec in zip(rows, vectors)])
        copy_rows(cur, f"{schema}.user_embeddings", ["user_id", "embedding"],
                  [[row[0], vec] for row, vec in zip(rows, vectors)])
        loaded += len(rows)
        print(f"  {loaded:,}/{n:,} rows", end="\r")
    print()
    conn.commit()

    conn.autocommit = True
    for table in ("users_inline", "users", "user_embeddings"):
        cur.execute(f"VACUUM ANALYZE {schema}.{table}")
    conn.autocommit = False

    print(f"  done in {time.perf_counter() - t0:.0f}s")


def main():
    labels = sys.argv[1:] or list(SIZES)
    embedded = int(open(DONE_FILE).read())
    for label in labels:
        if SIZES[label] > embedded:
            sys.exit(f"{label} needs {SIZES[label]:,} embeddings, only {embedded:,} done: "
                     f"run python 08_embed_profiles.py {SIZES[label]}")

    conn = psycopg2.connect(DB_DSN)
    for label in labels:
        build(conn, label, SIZES[label])
    conn.close()


if __name__ == "__main__":
    main()
