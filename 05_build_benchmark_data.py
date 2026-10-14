"""
Builds the benchmark datasets for the Storage & Indexing comparison.

For each size (3k, 100k, 1M rows) a schema `bench_<label>` holds the same data
in two storage designs:

  inline:   users_inline(id, name, about, ..., embedding)   one wide table
  separate: users(id, name, about, ...)                      profile columns
            user_embeddings(user_id -> users.id, embedding)  vectors only

Only 3,000 real profiles exist, so larger sizes are made by copying them:
row i takes the text of profile ((i-1) % 3000) + 1, and its embedding is that
profile's `profile_embedding` plus small Gaussian noise, re-normalised to unit
length. Rows 1-3000 keep their real embeddings unchanged. The noise keeps the
copies close to (but not identical to) their source, so the data stays
clustered by topic the way real profiles are, without exact duplicates.

No indexes are built here (apart from primary keys); 06_benchmark.py builds
and drops HNSW / IVFFlat indexes itself so each can be measured on its own.

Usage: python 05_build_benchmark_data.py [3k 100k 1m]   (default: all sizes)
"""

import io
import sys
import time

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
SIZES = {"3k": 3_000, "100k": 100_000, "1m": 1_000_000}
DIM = 384
NOISE_STD = 0.03   # per dimension; a copy stays at cosine ~0.85 to its source
SEED = 42
COPY_BATCH = 50_000

PROFILE_COLUMNS = """
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    about TEXT NOT NULL,
    enriched_about TEXT,
    field TEXT NOT NULL,
    skills TEXT[] NOT NULL DEFAULT '{}',
    degree_level TEXT,
    home_country TEXT,
    languages TEXT[] NOT NULL DEFAULT '{}'
"""
COPY_COLUMNS = "name, about, enriched_about, field, skills, degree_level, home_country, languages"


def load_source_embeddings(cur):
    cur.execute("SELECT id, profile_embedding FROM public.users ORDER BY id")
    rows = cur.fetchall()
    assert [r[0] for r in rows] == list(range(1, len(rows) + 1)), "expected ids 1..N"
    return np.array([r[1].to_numpy() for r in rows], dtype=np.float32)


def make_embeddings(source, n, rng):
    """Yield (start_id, block of embeddings) in batches of COPY_BATCH rows."""
    n_src = len(source)
    for start in range(0, n, COPY_BATCH):
        ids = np.arange(start, min(start + COPY_BATCH, n))
        block = source[ids % n_src].copy()
        noisy = ids >= n_src
        block[noisy] += rng.normal(0, NOISE_STD, (noisy.sum(), DIM)).astype(np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        yield start + 1, block


def build(conn, label, n, source):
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

    # Profile text: copied from the real profiles in SQL, cycling through them.
    n_src = len(source)
    for table in ("users", "users_inline"):
        cur.execute(f"""
            INSERT INTO {schema}.{table} (id, {COPY_COLUMNS})
            SELECT g, {COPY_COLUMNS}
            FROM generate_series(1, %s) AS g
            JOIN public.users u ON u.id = ((g - 1) %% %s) + 1
            """, (n, n_src))

    # Embeddings: generated in numpy, streamed in with COPY into a staging
    # table, then copied into both designs.
    cur.execute(f"CREATE TEMP TABLE staging (id INTEGER PRIMARY KEY, embedding vector({DIM}))")
    rng = np.random.default_rng(SEED)
    for start_id, block in make_embeddings(source, n, rng):
        buf = io.StringIO()
        for offset, vec in enumerate(block):
            buf.write(f"{start_id + offset}\t[{','.join(f'{x:.6f}' for x in vec)}]\n")
        buf.seek(0)
        cur.copy_expert("COPY staging (id, embedding) FROM STDIN", buf)
        print(f"  embeddings {start_id + len(block) - 1:,}/{n:,}", end="\r")
    print()

    cur.execute(f"""
        UPDATE {schema}.users_inline t SET embedding = s.embedding
        FROM staging s WHERE s.id = t.id""")
    cur.execute(f"""
        INSERT INTO {schema}.user_embeddings (user_id, embedding)
        SELECT id, embedding FROM staging""")
    cur.execute("DROP TABLE staging")
    conn.commit()

    # The UPDATE leaves dead row versions behind; VACUUM FULL rewrites the
    # table compactly so both designs are measured in a clean state.
    conn.autocommit = True
    for table in ("users_inline", "users", "user_embeddings"):
        cur.execute(f"VACUUM FULL ANALYZE {schema}.{table}")
    conn.autocommit = False

    print(f"  done in {time.perf_counter() - t0:.0f}s")


def main():
    labels = sys.argv[1:] or list(SIZES)
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    source = load_source_embeddings(conn.cursor())
    print(f"Loaded {len(source)} source embeddings")
    for label in labels:
        build(conn, label, SIZES[label], source)
    conn.close()


if __name__ == "__main__":
    main()
