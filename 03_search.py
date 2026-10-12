"""
Pure vector search vs. hybrid (vector + SQL filter) search over the
users table. Both are a single SQL query each -- the only difference
is hybrid_search adds a WHERE clause before ranking by similarity.

Each profile has two embeddings: one of the original template bio
(`about` -> `embedding`) and one of the enriched bio
(`enriched_about` -> `enriched_embedding`). The `bio` argument picks
which one to rank by, so the two can be compared on the same query.
"""

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost:5433/search_retrieval"
MODEL_NAME = "all-MiniLM-L6-v2"

# bio -> (embedding column, text column). Column names can't be passed as
# query parameters, so only these whitelisted names ever reach the SQL.
BIO_COLUMNS = {
    "original": ("embedding", "about"),
    "enriched": ("enriched_embedding", "enriched_about"),
}


def _search(conn, model, query, k, bio, conditions, params):
    emb_col, text_col = BIO_COLUMNS[bio]
    qvec = model.encode(query)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT id, name, field, degree_level, home_country, skills, {text_col},
               {emb_col} <=> %s AS distance
        FROM users
        {where_clause}
        ORDER BY {emb_col} <=> %s
        LIMIT %s
        """,
        [qvec, *params, qvec, k],
    )
    return cur.fetchall()


def pure_vector_search(conn, model, query, k=5, bio="enriched"):
    """Rank every profile by embedding similarity to the query. No filters."""
    return _search(conn, model, query, k, bio, [], [])


def hybrid_search(conn, model, query, k=5, bio="enriched", field=None,
                  skills=None, degree_level=None, home_country=None,
                  languages=None):
    """Same similarity ranking, but only among rows that pass SQL filters.

    field: exact match on users.field (e.g. "Computer Science")
    skills: list of skill tags that must ALL be present (e.g. ["python"])
    degree_level: "Bachelor", "Master" or "PhD"
    home_country: exact match (e.g. "Germany")
    languages: list of languages that must ALL be spoken (e.g. ["French"])
    """
    conditions = []
    params = []

    if field:
        conditions.append("field = %s")
        params.append(field)
    if skills:
        conditions.append("skills @> %s")
        params.append(skills)
    if degree_level:
        conditions.append("degree_level = %s")
        params.append(degree_level)
    if home_country:
        conditions.append("home_country = %s")
        params.append(home_country)
    if languages:
        conditions.append("languages @> %s")
        params.append(languages)

    return _search(conn, model, query, k, bio, conditions, params)


def print_results(label, rows):
    print(f"\n--- {label} ---")
    for _id, name, field, degree, country, skills, bio_text, distance in rows:
        print(f"{distance:.4f}  {name:20s} {field:25s} {degree:8s} {country:15s} {skills}")
        print(f"        {bio_text}")


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)

    query = "Computer Science student who knows Python"

    for bio in BIO_COLUMNS:
        pure = pure_vector_search(conn, model, query, k=5, bio=bio)
        print_results(f'Pure vector search [{bio} bio]: "{query}"', pure)

    hybrid = hybrid_search(conn, model, query, k=5, field="Computer Science")
    print_results(f'Hybrid search [enriched bio] (+ field=Computer Science): "{query}"', hybrid)

    query = "someone working on natural language processing and chatbots"
    hybrid = hybrid_search(conn, model, query, k=5, degree_level="Master",
                           languages=["German"])
    print_results(f'Hybrid search [enriched bio] (+ Master, speaks German): "{query}"', hybrid)

    conn.close()
