"""
Generates synthetic user profiles for the Search & Retrieval project.

Profiles are grounded in a hand-curated taxonomy of academic/professional
fields and their associated skills, so the data has a realistic structure
(skills cluster by field, but overlap across fields too). Bios are built
from varied templates that sometimes use a skill's exact tag and sometimes
a paraphrase/synonym (e.g. "nlp" vs "natural language processing") -- this
synonym gap is what makes semantic (vector) search meaningfully different
from plain keyword search, which is the whole point of this track.

Output: profiles.json (list of {name, about, field, skills})
"""

import json
import random

from faker import Faker

fake = Faker()
random.seed(42)
Faker.seed(42)

N_PROFILES = 3000

# field -> (weight, skill pool)
# Weights roughly mimic an uneven real cohort (CS/Data Science heavier).
FIELDS = {
    "Computer Science": (14, ["python", "databases", "ai", "nlp", "cloud",
                               "algorithms", "backend", "frontend", "devops",
                               "security", "mobile-dev", "machine-learning"]),
    "Data Science": (10, ["python", "statistics", "machine-learning",
                           "data-visualization", "sql", "r", "deep-learning",
                           "nlp", "big-data"]),
    "Business Administration": (9, ["leadership", "strategy", "finance",
                                     "operations", "project-management",
                                     "negotiation", "consulting"]),
    "Design": (7, ["ui-design", "ux-research", "prototyping", "figma",
                   "branding", "typography", "user-testing"]),
    "Psychology": (6, ["research-methods", "statistics", "counseling",
                        "behavioral-analysis", "survey-design"]),
    "Biology": (6, ["lab-research", "genetics", "microbiology",
                     "data-analysis", "fieldwork"]),
    "Marketing": (8, ["seo", "content-strategy", "social-media", "branding",
                       "analytics", "copywriting"]),
    "Mechanical Engineering": (6, ["cad", "robotics", "thermodynamics",
                                     "manufacturing", "matlab"]),
    "Economics": (7, ["econometrics", "statistics", "policy-analysis",
                        "forecasting", "game-theory"]),
    "Mathematics": (5, ["statistics", "algorithms", "modeling",
                          "machine-learning", "cryptography"]),
    "Political Science": (4, ["policy-analysis", "research-methods",
                                "public-speaking", "international-relations"]),
    "Environmental Science": (5, ["sustainability", "gis", "fieldwork",
                                     "data-analysis", "policy-analysis"]),
    "Finance": (8, ["financial-modeling", "valuation", "risk-management",
                      "excel", "forecasting"]),
    "Communications": (5, ["public-speaking", "content-strategy",
                             "journalism", "social-media", "copywriting"]),
    "Architecture": (4, ["cad", "sustainability", "modeling",
                           "urban-planning", "prototyping"]),
}

# skill -> list of paraphrases used in bio text instead of the raw tag
PARAPHRASES = {
    "nlp": ["natural language processing", "language models", "text understanding systems"],
    "ai": ["artificial intelligence", "intelligent systems", "AI-driven applications"],
    "machine-learning": ["ML", "predictive modeling", "training models on data"],
    "deep-learning": ["neural networks", "deep neural nets"],
    "cloud": ["cloud infrastructure", "AWS/Azure deployments", "distributed cloud systems"],
    "databases": ["data storage systems", "SQL and database design", "structured data systems"],
    "data-visualization": ["turning data into visual stories", "dashboards and charts"],
    "ux-research": ["understanding how users behave", "user interviews and usability studies"],
    "financial-modeling": ["building financial forecasts", "modeling company valuations"],
    "sustainability": ["environmentally conscious design", "sustainable systems thinking"],
    "policy-analysis": ["analyzing public policy", "evaluating government programs"],
    "content-strategy": ["planning content for audiences", "editorial strategy"],
}

INTEREST_OPENERS = [
    "Interested in {topic}.",
    "Passionate about {topic}.",
    "Currently exploring {topic}.",
    "Spends most free time learning about {topic}.",
    "Focused on {topic} lately.",
    "Really into {topic} these days.",
    "Has been diving into {topic}.",
    "Enjoys working on anything related to {topic}.",
    "Can't stop thinking about {topic}.",
    "Always experimenting with {topic}.",
    "Spent the last year getting deeper into {topic}.",
    "Drawn to {topic} more than anything else.",
    "{topic} has been the main focus recently.",
    "Keeps coming back to {topic}.",
    "Tries to spend every free hour on {topic}.",
]

PROJECT_CLOSERS = [
    "Worked on a {project} last semester.",
    "Recently contributed to a {project}.",
    "Building a {project} on the side.",
    "Part of a student team working on a {project}.",
    "Looking to collaborate on a {project}.",
    "Just wrapped up a {project}.",
    "Currently in the middle of a {project}.",
    "Started a {project} over the summer.",
    "Still iterating on a {project} with a couple of friends.",
    "",  # sometimes omit entirely
    "",
]

GOAL_SENTENCES = [
    "Looking for people to build something with.",
    "Open to new collaborations.",
    "Likes pairing theory with hands-on projects.",
    "Enjoys explaining technical ideas to non-technical people.",
    "Tries to apply classroom concepts to real datasets.",
    "Big fan of casual hackathons on weekends.",
    "Always up for a good whiteboard session.",
    "Prefers learning by building over reading textbooks.",
    "",
    "",
    "",
]

FIELD_MENTIONS = [
    "{field} student.",
    "Studying {field}.",
    "{field} major.",
    "Comes from a {field} background.",
    "In the {field} program.",
]

PROJECT_NOUNS = [
    "chatbot project", "research paper", "capstone project", "hackathon entry",
    "open-source tool", "startup idea", "data pipeline", "mobile app",
    "case competition", "community initiative", "lab study", "design sprint",
]


def phrase_for(skill: str) -> str:
    """Return either the raw skill tag or a paraphrase, chosen randomly."""
    options = [skill.replace("-", " ")] + PARAPHRASES.get(skill, [])
    return random.choice(options)


def build_about(field: str, skills: list[str]) -> str:
    # Pick 1-2 skills to actually talk about in prose (not an exhaustive list)
    highlighted = random.sample(skills, k=min(len(skills), random.choice([1, 2])))
    topic = " and ".join(phrase_for(s) for s in highlighted)

    sentences = [random.choice(INTEREST_OPENERS).format(topic=topic)]

    closer = random.choice(PROJECT_CLOSERS)
    if closer:
        sentences.append(closer.format(project=random.choice(PROJECT_NOUNS)))

    goal = random.choice(GOAL_SENTENCES)
    if goal:
        sentences.append(goal)

    if random.random() < 0.4:
        sentences.append(random.choice(FIELD_MENTIONS).format(field=field))

    random.shuffle(sentences)
    sentences = [s[0].upper() + s[1:] for s in sentences]
    return " ".join(sentences)


def generate_profiles(n: int) -> list[dict]:
    field_names = list(FIELDS.keys())
    weights = [FIELDS[f][0] for f in field_names]

    profiles = []
    for i in range(1, n + 1):
        field = random.choices(field_names, weights=weights, k=1)[0]
        pool = FIELDS[field][1]
        k = random.randint(3, min(6, len(pool)))
        skills = random.sample(pool, k=k)

        # ~12% chance of one cross-field "wildcard" skill, for realistic noise
        # and to make hybrid filtering actually matter.
        if random.random() < 0.12:
            other_field = random.choice([f for f in field_names if f != field])
            wildcard = random.choice(FIELDS[other_field][1])
            if wildcard not in skills:
                skills.append(wildcard)

        profiles.append({
            "id": i,
            "name": fake.name(),
            "about": build_about(field, skills),
            "field": field,
            "skills": skills,
        })
    return profiles


if __name__ == "__main__":
    profiles = generate_profiles(N_PROFILES)
    with open("profiles.json", "w") as f:
        json.dump(profiles, f, indent=2)
    print(f"Generated {len(profiles)} profiles -> profiles.json")
    print("Example:")
    print(json.dumps(profiles[0], indent=2))
