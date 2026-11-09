"""
Builds the large profile dataset for the Storage & Indexing benchmarks from
nvidia/Nemotron-Personas-USA (CC-BY-4.0): 1,000,000 individually written US
personas with census-shaped demographics.

Every row is a different text, unlike copies of our 3,000 profiles with noise
added, so ANN indexes show a real recall/speed trade-off at 100k and 1M rows.

Each persona is mapped onto the same idea as our `users` table:

  id               1..N after a seeded shuffle, so any id range (1..100k)
                   is a random sample of the whole dataset
  source_id        uuid in Nemotron
  name             parsed from the persona text
  about            short bio (professional_persona, ~330 chars)
  details          long text for wide-row (TOAST) tests: the skills,
                   cultural background and hobby paragraphs (~2,000 chars)
  field            occupation
  skills           text[] from skills_and_expertise_list
  degree_level, study_field, age, gender, home_state, home_city,
  career_goal      filter / display columns
  hobbies          text[]
  profile_text     field + skills + about: the text that gets embedded (same
                   idea as profile_text in 02_embed_and_load.py)

Input:  data/raw/nemotron/*.parquet (download with the command in the README
        of nvidia/Nemotron-Personas-USA, or `huggingface-cli download`)
Output: data/profiles_1m.parquet and data/profiles_sample.json (20 rows)

Usage: python 07_build_profiles.py
"""

import ast
import glob
import json
import re

import numpy as np
import pandas as pd

SEED = 42
OUT_FILE = "data/profiles_1m.parquet"
SAMPLE_FILE = "data/profiles_sample.json"

COLUMNS = [
    "uuid", "professional_persona", "skills_and_expertise",
    "skills_and_expertise_list", "cultural_background", "hobbies_and_interests",
    "hobbies_and_interests_list", "career_goals_and_ambitions", "sex", "age",
    "education_level", "bachelors_field", "occupation", "city", "state",
    "sports_persona", "arts_persona",
]

EDUCATION = {
    "less_than_9th": "Less than high school",
    "9th_12th_no_diploma": "Less than high school",
    "high_school": "High school",
    "some_college": "Some college",
    "associates": "Associate",
    "bachelors": "Bachelor",
    "graduate": "Graduate",
}

# Runs of 2-3 capitalised words, e.g. "Mary Alberti". The bio can open with
# the name or with a phrase ("An experienced broker, Adela Scott ..."), so the
# name is the first run that also appears in another persona text.
NAME_RE = re.compile(r"\b[A-Z][\w'’.\-]+(?: [A-Z][\w'’.\-]+){1,2}\b")


def parse_list(value):
    """Nemotron stores lists as Python-literal strings: "['a', 'b']"."""
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [str(s).strip().lower() for s in items if str(s).strip()]


def find_name(bio, *others):
    for candidate in NAME_RE.findall(bio):
        if any(candidate in other for other in others):
            return candidate
    return None


def pretty(label):
    return label.replace("_or_", " / ").replace("_", " ").capitalize() if label else None


def main():
    paths = sorted(glob.glob("data/raw/nemotron/*.parquet"))
    df = pd.concat((pd.read_parquet(p, columns=COLUMNS) for p in paths), ignore_index=True)
    print(f"Read {len(df):,} personas from {len(paths)} files")

    out = pd.DataFrame({
        "source_id": df["uuid"],
        "name": [find_name(*t) for t in
                 zip(df["professional_persona"], df["sports_persona"], df["arts_persona"])],
        "about": df["professional_persona"],
        "details": df["skills_and_expertise"] + "\n\n" + df["cultural_background"]
                   + "\n\n" + df["hobbies_and_interests"],
        "field": df["occupation"].map(pretty),
        "skills": df["skills_and_expertise_list"].map(parse_list),
        "degree_level": df["education_level"].map(EDUCATION),
        "study_field": df["bachelors_field"].map(pretty),
        "age": df["age"],
        "gender": df["sex"].str.lower(),
        "home_country": "USA",
        "home_state": df["state"],
        "home_city": df["city"],
        "career_goal": df["career_goals_and_ambitions"],
        "hobbies": df["hobbies_and_interests_list"].map(parse_list),
    })
    print(f"Names found: {out['name'].notna().mean():.1%}")

    before = len(out)
    out = out.drop_duplicates(subset="about")
    print(f"Dropped {before - len(out):,} duplicate bios")

    out = out.sample(frac=1, random_state=SEED).reset_index(drop=True)
    out.insert(0, "id", np.arange(1, len(out) + 1))
    out["profile_text"] = [f"{f}. Skills: {', '.join(s)}. {a}"
                           for f, s, a in zip(out["field"], out["skills"], out["about"])]

    out.to_parquet(OUT_FILE, index=False)
    print(f"Wrote {len(out):,} profiles -> {OUT_FILE}")

    sample = out.head(20).astype(object).where(out.head(20).notna(), None)
    with open(SAMPLE_FILE, "w") as f:
        json.dump(sample.to_dict(orient="records"), f, indent=2, default=list)
    print(f"Wrote 20 example rows -> {SAMPLE_FILE}")


if __name__ == "__main__":
    main()
