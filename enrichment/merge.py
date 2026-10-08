"""Merge base profiles with enrichment output chunks into profiles_enriched.json.

Run after every chunk passes enrichment/validate.py.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent

base = {p["id"]: p for p in json.loads(Path("profiles.json").read_text())}
merged = []
for chunk in sorted((ROOT / "output").glob("chunk_*.json")):
    for o in json.loads(chunk.read_text()):
        merged.append({**base[o["id"]], **o})

assert sorted(p["id"] for p in merged) == sorted(base), "missing or duplicate ids"
Path("profiles_enriched.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False))

print(f"Wrote {len(merged)} profiles -> profiles_enriched.json")
for key in ("degree_level", "gender", "home_country"):
    print(f"{key}: {Counter(p[key] for p in merged).most_common(8)}")
dupes = sum(n - 1 for n in Counter(p["enriched_about"] for p in merged).values() if n > 1)
print(f"duplicate bios: {dupes}")
