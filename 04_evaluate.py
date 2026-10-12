"""
Evaluates pure vector search vs. hybrid search, on both the original and the
enriched bio embeddings, over a fixed set of test queries.

Each test query has two parts:
  - `filters`: the hard requirements in the query (field, degree, country,
    language). Hybrid search passes these to SQL; pure search only sees them
    as words in the query text.
  - `topic_skills`: the subject the query is about. A profile is on-topic if
    it has at least one of these skill tags.

A returned profile counts as relevant only if it meets every filter AND is
on-topic. The score is precision@k: the share of the top k results that are
relevant. Misses are split into "broke a requirement" vs. "off-topic" to show
why each setup fails.

Note: relevance comes from the structured columns, not from the bio text the
embeddings were made from, so the search never sees the answer key directly.
"""

import importlib

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

search = importlib.import_module("03_search")

K_VALUES = (5, 10)
RESULTS_FILE = "evaluation_results.md"

QUERIES = [
    {"query": "Computer Science student who knows Python",
     "filters": {"field": "Computer Science"},
     "topic_skills": {"python"}},
    {"query": "PhD student in Biology working on genetics",
     "filters": {"field": "Biology", "degree_level": "PhD"},
     "topic_skills": {"genetics"}},
    {"query": "someone into natural language processing and chatbots",
     "filters": {},
     "topic_skills": {"nlp"}},
    {"query": "Master's student in Finance who does risk management",
     "filters": {"field": "Finance", "degree_level": "Master"},
     "topic_skills": {"risk-management"}},
    {"query": "Design student doing UX research and user testing",
     "filters": {"field": "Design"},
     "topic_skills": {"ux-research", "user-testing"}},
    {"query": "Mechanical engineer interested in robotics",
     "filters": {"field": "Mechanical Engineering"},
     "topic_skills": {"robotics"}},
    {"query": "Data Science student from Germany who builds deep learning models",
     "filters": {"field": "Data Science", "home_country": "Germany"},
     "topic_skills": {"deep-learning", "machine-learning"}},
    {"query": "Marketing student skilled in SEO and social media who speaks Spanish",
     "filters": {"field": "Marketing", "languages": ["Spanish"]},
     "topic_skills": {"seo", "social-media"}},
    {"query": "Environmental scientist working with GIS and maps",
     "filters": {"field": "Environmental Science"},
     "topic_skills": {"gis"}},
    {"query": "Economics bachelor student into econometrics and causal inference",
     "filters": {"field": "Economics", "degree_level": "Bachelor"},
     "topic_skills": {"econometrics"}},
]

SETUPS = [
    ("pure / original", "original", False),
    ("pure / enriched", "enriched", False),
    ("hybrid / original", "original", True),
    ("hybrid / enriched", "enriched", True),
]


def load_profiles(conn):
    cur = conn.cursor()
    cur.execute("SELECT id, field, degree_level, home_country, languages, skills FROM users")
    return {
        row[0]: dict(zip(("field", "degree_level", "home_country", "languages", "skills"), row[1:]))
        for row in cur.fetchall()
    }


def meets_filters(profile, filters):
    for key, value in filters.items():
        if key == "languages":
            if not set(value) <= set(profile["languages"]):
                return False
        elif profile[key] != value:
            return False
    return True


def judge(profile, test):
    """Return 'relevant', 'broke requirement' or 'off-topic'."""
    if not meets_filters(profile, test["filters"]):
        return "broke requirement"
    if not test["topic_skills"] & set(profile["skills"]):
        return "off-topic"
    return "relevant"


def run_setup(conn, model, test, bio, hybrid, k):
    if hybrid:
        return search.hybrid_search(conn, model, test["query"], k=k, bio=bio, **test["filters"])
    return search.pure_vector_search(conn, model, test["query"], k=k, bio=bio)


def main():
    model = SentenceTransformer(search.MODEL_NAME)
    conn = psycopg2.connect(search.DB_DSN)
    register_vector(conn)
    profiles = load_profiles(conn)

    k_max = max(K_VALUES)
    # scores[setup][k] -> list of precision values, one per query
    scores = {name: {k: [] for k in K_VALUES} for name, _, _ in SETUPS}
    misses = {name: {"broke requirement": 0, "off-topic": 0} for name, _, _ in SETUPS}
    per_query = []

    for test in QUERIES:
        row = {"query": test["query"]}
        for name, bio, hybrid in SETUPS:
            rows = run_setup(conn, model, test, bio, hybrid, k_max)
            verdicts = [judge(profiles[r[0]], test) for r in rows]
            for k in K_VALUES:
                scores[name][k].append(verdicts[:k].count("relevant") / k)
            for v in verdicts:
                if v != "relevant":
                    misses[name][v] += 1
            row[name] = scores[name][5][-1]
        per_query.append(row)

    conn.close()

    setup_names = [name for name, _, _ in SETUPS]
    lines = ["# Search evaluation", "",
             f"{len(QUERIES)} test queries, model `{search.MODEL_NAME}`. "
             "Relevant = meets every hard requirement in the query AND has a matching skill tag.", "",
             "## Average precision", "",
             "| setup | " + " | ".join(f"P@{k}" for k in K_VALUES)
             + f" | broke requirement (of {len(QUERIES) * k_max}) | off-topic |",
             "|---|" + "---|" * (len(K_VALUES) + 2)]
    for name in setup_names:
        avgs = " | ".join(f"{sum(scores[name][k]) / len(QUERIES):.2f}" for k in K_VALUES)
        lines.append(f"| {name} | {avgs} | {misses[name]['broke requirement']} | {misses[name]['off-topic']} |")

    lines += ["", "## Precision@5 per query", "",
              "| query | " + " | ".join(setup_names) + " |",
              "|---|" + "---|" * len(setup_names)]
    for row in per_query:
        lines.append(f"| {row['query']} | " + " | ".join(f"{row[n]:.1f}" for n in setup_names) + " |")

    report = "\n".join(lines) + "\n"
    with open(RESULTS_FILE, "w") as f:
        f.write(report)
    print(report)
    print(f"Saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
