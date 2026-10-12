"""
Search over the users table, three ways:

- keyword_search: Postgres full-text search on the bio text (matches words,
  not meaning). The baseline that the project brief says falls short.
- vector_search: rank by embedding similarity (meaning, not exact words).
- fused_search: run both and merge the two rankings with reciprocal rank
  fusion, so a profile that ranks well on both rises to the top.

Every function takes the same optional SQL filters (field, skills, degree,
country, languages). With no filters it is "pure" search; with filters it is
"hybrid" search -- the WHERE clause is applied before ranking.

`bio` picks which text/embedding pair to search:
  original -> about / embedding                      (template bio)
  enriched -> enriched_about / enriched_embedding    (Claude-enriched bio)
  profile  -> profile_text / profile_embedding       (field + skills +
                                                      interests + enriched bio)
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
    "profile": ("profile_embedding", "profile_text"),
}

# Reciprocal rank fusion: score = sum of 1 / (RRF_K + rank) over both lists.
# 60 is the standard constant; it keeps one top-1 hit from dominating.
RRF_K = 60
FUSION_CANDIDATES = 50

# The query's words OR-ed together (plainto_tsquery would AND them, and a
# 10-word query then almost never matches anyone). English stemming and
# stop-word removal come from the 'english' config.
TSQUERY = "to_tsquery('english', replace(plainto_tsquery('english', %s)::text, ' & ', ' | '))"


def _filters(field=None, skills=None, degree_level=None, home_country=None,
             languages=None):
    """SQL filters -> (list of conditions, list of params).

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

    return conditions, params


def _where(conditions):
    return f"WHERE {' AND '.join(conditions)}" if conditions else ""


def vector_search(conn, model, query, k=5, bio="enriched", **filters):
    """Rank profiles by embedding similarity to the query (lower = closer)."""
    emb_col, text_col = BIO_COLUMNS[bio]
    qvec = model.encode(query)
    conditions, params = _filters(**filters)

    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT id, name, field, degree_level, home_country, skills, {text_col},
               {emb_col} <=> %s AS score
        FROM users
        {_where(conditions)}
        ORDER BY {emb_col} <=> %s
        LIMIT %s
        """,
        [qvec, *params, qvec, k],
    )
    return cur.fetchall()


def keyword_search(conn, model, query, k=5, bio="enriched", **filters):
    """Full-text search on the bio text (higher = better). Only profiles that
    contain at least one query word are returned, so it can return fewer than
    k rows. `model` is unused; it is accepted so all searches share a signature."""
    _, text_col = BIO_COLUMNS[bio]
    conditions, params = _filters(**filters)
    conditions.append(f"to_tsvector('english', {text_col}) @@ {TSQUERY}")

    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT id, name, field, degree_level, home_country, skills, {text_col},
               ts_rank_cd(to_tsvector('english', {text_col}), {TSQUERY}) AS score
        FROM users
        {_where(conditions)}
        ORDER BY score DESC
        LIMIT %s
        """,
        [query, *params, query, k],
    )
    return cur.fetchall()


def fused_search(conn, model, query, k=5, bio="enriched", **filters):
    """Vector and keyword rankings merged with reciprocal rank fusion
    (higher = better). Both lists get the same SQL filters."""
    emb_col, text_col = BIO_COLUMNS[bio]
    qvec = model.encode(query)
    conditions, params = _filters(**filters)
    kw_conditions = conditions + [f"to_tsvector('english', {text_col}) @@ {TSQUERY}"]

    cur = conn.cursor()
    cur.execute(
        f"""
        WITH vec AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY {emb_col} <=> %s) AS rank
            FROM users
            {_where(conditions)}
            ORDER BY {emb_col} <=> %s
            LIMIT %s
        ),
        kw AS (
            SELECT id, ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(to_tsvector('english', {text_col}), {TSQUERY}) DESC
                   ) AS rank
            FROM users
            {_where(kw_conditions)}
            ORDER BY rank
            LIMIT %s
        )
        SELECT u.id, u.name, u.field, u.degree_level, u.home_country, u.skills, u.{text_col},
               COALESCE(1.0 / (%s + vec.rank), 0) + COALESCE(1.0 / (%s + kw.rank), 0) AS score
        FROM vec
        FULL JOIN kw USING (id)
        JOIN users u USING (id)
        ORDER BY score DESC
        LIMIT %s
        """,
        [qvec, *params, qvec, FUSION_CANDIDATES,
         query, *params, query, FUSION_CANDIDATES,
         RRF_K, RRF_K, k],
    )
    return cur.fetchall()


def pure_vector_search(conn, model, query, k=5, bio="enriched"):
    """Rank every profile by embedding similarity to the query. No filters."""
    return vector_search(conn, model, query, k, bio)


def hybrid_search(conn, model, query, k=5, bio="enriched", **filters):
    """Same similarity ranking, but only among rows that pass SQL filters."""
    return vector_search(conn, model, query, k, bio, **filters)


def print_results(label, rows):
    print(f"\n--- {label} ---")
    for _id, name, field, degree, country, skills, bio_text, score in rows:
        print(f"{score:.4f}  {name:20s} {field:25s} {degree:8s} {country:15s} {skills}")
        print(f"        {bio_text}")


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)

    query = "Computer Science student who knows Python"

    print_results(f'Keyword search [original bio]: "{query}"',
                  keyword_search(conn, model, query, bio="original"))
    for bio in BIO_COLUMNS:
        print_results(f'Pure vector search [{bio}]: "{query}"',
                      pure_vector_search(conn, model, query, bio=bio))

    query = "someone working on natural language processing and chatbots"
    filters = {"degree_level": "Master", "languages": ["German"]}
    print_results(f'Hybrid vector search [profile] (+ Master, speaks German): "{query}"',
                  hybrid_search(conn, model, query, bio="profile", **filters))
    print_results(f'Fused search [profile] (+ Master, speaks German): "{query}"',
                  fused_search(conn, model, query, bio="profile", **filters))

    conn.close()
