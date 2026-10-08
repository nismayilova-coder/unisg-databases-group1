"""Patch rewritten bios (enrichment/rewrite/batch_NN.out.json) back into the
output chunks. Each .out.json is a list of {id, enriched_about, research_interests}."""

import json
from pathlib import Path

ROOT = Path(__file__).parent

patches = {}
for f in sorted((ROOT / "rewrite").glob("batch_*.out.json")):
    for r in json.loads(f.read_text()):
        patches[r["id"]] = r

for chunk in sorted((ROOT / "output").glob("chunk_*.json")):
    rows = json.loads(chunk.read_text())
    for o in rows:
        if o["id"] in patches:
            o["enriched_about"] = patches[o["id"]]["enriched_about"]
            o["research_interests"] = patches[o["id"]]["research_interests"]
    chunk.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
print(f"Applied {len(patches)} rewrites")
