"""Pre-assign degree_level and home_country to each profile (seeded), so the
cohort distribution is controlled rather than left to the writer.
Rewrites enrichment/input/chunk_NN.json from profiles.json."""

import json
import random
from pathlib import Path

random.seed(7)
ROOT = Path(__file__).parent

DEGREES = {"Bachelor": 50, "Master": 38, "PhD": 12}
COUNTRIES = {
    "Switzerland": 35, "Germany": 12, "Austria": 4, "Italy": 4, "France": 3,
    "Liechtenstein": 2, "Netherlands": 2, "Spain": 2, "United Kingdom": 2,
    "Poland": 2, "Sweden": 1, "Greece": 1, "Portugal": 1, "Ukraine": 1,
    "Turkey": 2, "United States": 4, "Canada": 1, "Mexico": 1, "Brazil": 2,
    "Argentina": 1, "Colombia": 1, "China": 4, "India": 4, "South Korea": 2,
    "Japan": 1, "Singapore": 1, "Vietnam": 1, "Indonesia": 1, "Nigeria": 1,
    "Kenya": 1, "Egypt": 1, "South Africa": 1, "Iran": 1, "Azerbaijan": 1,
    "Israel": 1, "Australia": 1,
}

profiles = json.loads(Path("profiles.json").read_text())
for p in profiles:
    p["degree_level"] = random.choices(list(DEGREES), weights=DEGREES.values())[0]
    p["home_country"] = random.choices(list(COUNTRIES), weights=COUNTRIES.values())[0]
for i in range(0, len(profiles), 100):
    (ROOT / "input" / f"chunk_{i // 100:02d}.json").write_text(
        json.dumps(profiles[i:i + 100], indent=1))
