"""
Embeds each profile's `about` text with a local sentence-transformers model
(all-MiniLM-L6-v2, 384-dim, no API key needed) and loads everything into
the Postgres `users` table (profiles.json -> users).
"""

import json

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    with open("profiles.json") as f:
        profiles = json.load(f)
    print(f"Loaded {len(profiles)} profiles")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    about_texts = [p["about"] for p in profiles]
    print("Generating embeddings...")
    embeddings = model.encode(about_texts, batch_size=64, show_progress_bar=True)

    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    cur = conn.cursor()

    print("Clearing existing rows...")
    cur.execute("TRUNCATE TABLE users RESTART IDENTITY")

    print("Inserting profiles with embeddings...")
    for p, emb in zip(profiles, embeddings):
        cur.execute(
            """
            INSERT INTO users (id, name, about, field, skills, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (p["id"], p["name"], p["about"], p["field"], p["skills"], emb),
        )

    conn.commit()

    cur.execute("SELECT COUNT(*) FROM users")
    count = cur.fetchone()[0]
    print(f"Done. {count} rows in users table.")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
