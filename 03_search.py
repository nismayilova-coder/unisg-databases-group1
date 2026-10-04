"""
Pure vector search vs. hybrid (vector + SQL filter) search over the
users table. Both are a single SQL query each -- the only difference
is hybrid_search adds a WHERE clause before ranking by similarity.
"""

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"


def pure_vector_search(conn, model, query, k=5):
    """Rank every profile by embedding similarity to the query. No filters."""
    qvec = model.encode(query)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT name, field, skills, about, embedding <=> %s AS distance
        FROM users
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (qvec, qvec, k),
    )
    return cur.fetchall()


def hybrid_search(conn, model, query, k=5, field=None, skills=None):
    """Same similarity ranking, but only among rows that pass SQL filters.

    field: exact match on users.field (e.g. "Computer Science")
    skills: list of skill tags that must ALL be present (e.g. ["python"])
    """
    qvec = model.encode(query)
    conditions = []
    params = []

    if field:
        conditions.append("field = %s")
        params.append(field)
    if skills:
        conditions.append("skills @> %s")
        params.append(skills)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT name, field, skills, about, embedding <=> %s AS distance
        FROM users
        {where_clause}
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        [qvec, *params, qvec, k],
    )
    return cur.fetchall()


def print_results(label, rows):
    print(f"\n--- {label} ---")
    for name, field, skills, about, distance in rows:
        print(f"{distance:.4f}  {name:20s} {field:25s} {skills}")
        print(f"        {about}")


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)

    query = "Computer Science student who knows Python"

    pure = pure_vector_search(conn, model, query, k=5)
    print_results(f'Pure vector search: "{query}"', pure)

    hybrid = hybrid_search(conn, model, query, k=5, field="Computer Science")
    print_results(f'Hybrid search (+ field=Computer Science): "{query}"', hybrid)

    conn.close()
