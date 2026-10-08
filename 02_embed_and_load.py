"""
Embeds each profile's `about` and `enriched_about` text with a local
sentence-transformers model (all-MiniLM-L6-v2, 384-dim, no API key needed)
and loads everything into the Postgres `users` table
(profiles_enriched.json -> users).

Both bios get their own vector column (`embedding`, `enriched_embedding`) so
search quality can be compared between the original and enriched text.
"""

import json

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"
PROFILES_FILE = "profiles_enriched.json"


def main():
    with open(PROFILES_FILE) as f:
        profiles = json.load(f)
    print(f"Loaded {len(profiles)} profiles from {PROFILES_FILE}")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings for original bios...")
    embeddings = model.encode([p["about"] for p in profiles],
                              batch_size=64, show_progress_bar=True)
    print("Generating embeddings for enriched bios...")
    enriched_embeddings = model.encode([p["enriched_about"] for p in profiles],
                                       batch_size=64, show_progress_bar=True)

    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    cur = conn.cursor()

    print("Clearing existing rows...")
    cur.execute("TRUNCATE TABLE users RESTART IDENTITY")

    print("Inserting profiles with embeddings...")
    for p, emb, enriched_emb in zip(profiles, embeddings, enriched_embeddings):
        cur.execute(
            """
            INSERT INTO users (
                id, name, about, field, skills, embedding,
                age, gender, home_country, home_city, degree_level,
                year_of_study, languages, research_interests, career_goal,
                hobbies, work_experience, enriched_about, enriched_embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (p["id"], p["name"], p["about"], p["field"], p["skills"], emb,
             p["age"], p["gender"], p["home_country"], p["home_city"],
             p["degree_level"], p["year_of_study"], p["languages"],
             p["research_interests"], p["career_goal"], p["hobbies"],
             p["work_experience"], p["enriched_about"], enriched_emb),
        )

    conn.commit()

    cur.execute("SELECT COUNT(*) FROM users")
    count = cur.fetchone()[0]
    print(f"Done. {count} rows in users table.")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
