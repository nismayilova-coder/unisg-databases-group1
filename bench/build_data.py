"""
Build the two schema designs for the storage & indexing benchmark at a given
dataset size.

  Design A (inline):   bench_inline_<n>(id, name, about, field, skills, embedding)
  Design B (separate): bench_users_<n>(id, name, about, field, skills)
                       bench_emb_<n>(user_id -> bench_users_<n>.id, embedding)

The first 3,000 rows are the real enriched profiles from the `users` table
(enriched_about / enriched_embedding). Rows beyond that are new synthetic
profiles from 01_generate_profiles.py (different seed), each embedded with the
same all-MiniLM-L6-v2 model, so the larger datasets have real embeddings of
distinct texts. Embeddings are cached in bench/cache/ so reruns are fast.

(An earlier version made large datasets by adding noise to the 3,000 real
vectors. That produced hundreds of near-equidistant copies per profile and made
HNSW recall look artificially low, so it was replaced.)

Usage: python bench/build_data.py 3000 100000 1000000
"""

import importlib.util
import io
import random
import sys
import time
from pathlib import Path

import numpy as np
import psycopg2
from faker import Faker
from pgvector.psycopg2 import register_vector

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"
COPY_BATCH = 50_000
SYNTH_SEED = 2026
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"


def fetch_real(cur):
    cur.execute("""
        SELECT id, name, enriched_about, field, skills, enriched_embedding
        FROM users ORDER BY id
    """)
    rows = cur.fetchall()
    emb = np.array([r[5].to_numpy() for r in rows], dtype=np.float32)
    return [r[:5] for r in rows], emb


def synthetic(count: int):
    """`count` new profiles from the project generator plus their embeddings."""
    rows_path = CACHE / f"synthetic_{count}.npy"
    text_path = CACHE / f"synthetic_{count}.txt"
    spec = importlib.util.spec_from_file_location("gen", ROOT.parent / "01_generate_profiles.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    random.seed(SYNTH_SEED)
    Faker.seed(SYNTH_SEED)
    profiles = gen.generate_profiles(count)
    rows = [(None, p["name"], p["about"], p["field"], p["skills"]) for p in profiles]

    if rows_path.exists():
        return rows, np.load(rows_path)
    from sentence_transformers import SentenceTransformer
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    print(f"  embedding {count:,} synthetic bios on {device}...")
    emb = model.encode([r[2] for r in rows], batch_size=256,
                       show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
    CACHE.mkdir(exist_ok=True)
    np.save(rows_path, emb)
    text_path.write_text("\n".join(r[2] for r in rows[:20]))  # sample for inspection
    return rows, emb


def vec_text(v) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def pg_array(items) -> str:
    return "{" + ",".join('"' + s.replace('"', '\\"') + '"' for s in items) + "}"


def tsv(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\t", " ").replace("\n", " ")


def build(conn, n: int, synth_cache: dict):
    cur = conn.cursor()
    rows, emb = fetch_real(cur)
    if n > len(rows):
        extra = n - len(rows)
        if extra not in synth_cache:
            synth_cache[extra] = synthetic(extra)
        s_rows, s_emb = synth_cache[extra]
        rows, emb = rows + s_rows, np.vstack([emb, s_emb])
    rows, emb = rows[:n], emb[:n]

    a, bu, be = f"bench_inline_{n}", f"bench_users_{n}", f"bench_emb_{n}"
    cur.execute(f"DROP TABLE IF EXISTS {a}, {be}, {bu}")
    cur.execute(f"""
        CREATE TABLE {a} (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, about TEXT NOT NULL,
            field TEXT NOT NULL, skills TEXT[] NOT NULL, embedding vector(384) NOT NULL)
    """)
    cur.execute(f"""
        CREATE TABLE {bu} (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, about TEXT NOT NULL,
            field TEXT NOT NULL, skills TEXT[] NOT NULL)
    """)
    cur.execute(f"""
        CREATE TABLE {be} (
            user_id INTEGER PRIMARY KEY REFERENCES {bu}(id) ON DELETE CASCADE,
            embedding vector(384) NOT NULL)
    """)
    conn.commit()

    t0 = time.time()
    for start in range(0, n, COPY_BATCH):
        buf_a, buf_u, buf_e = io.StringIO(), io.StringIO(), io.StringIO()
        for i in range(start, min(start + COPY_BATCH, n)):
            _, name, about, field, skills = rows[i]
            uid = i + 1
            base = f"{uid}\t{tsv(name)}\t{tsv(about)}\t{tsv(field)}\t{pg_array(skills)}"
            vt = vec_text(emb[i])
            buf_a.write(f"{base}\t{vt}\n")
            buf_u.write(f"{base}\n")
            buf_e.write(f"{uid}\t{vt}\n")
        for buf, table in ((buf_a, a), (buf_u, bu), (buf_e, be)):
            buf.seek(0)
            cur.copy_expert(f"COPY {table} FROM STDIN", buf)
        conn.commit()
        print(f"  {min(start + COPY_BATCH, n):>9,}/{n:,} rows  ({time.time() - t0:.0f}s)")

    conn.autocommit = True
    for t in (a, bu, be):
        cur.execute(f"VACUUM ANALYZE {t}")
    conn.autocommit = False
    print(f"Built {a}, {bu}, {be} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    sizes = sorted(int(a) for a in sys.argv[1:] or ["3000"])
    # Generate synthetic rows once for the largest size; smaller sizes reuse a prefix.
    cache = {}
    if sizes[-1] > 3000:
        cache_key = sizes[-1] - 3000
        cache[cache_key] = synthetic(cache_key)
        for n in sizes[:-1]:
            if n > 3000:
                r, e = cache[cache_key]
                cache[n - 3000] = (r[:n - 3000], e[:n - 3000])
    for n in sizes:
        print(f"Building n={n:,}")
        build(conn, n, cache)
    conn.close()
