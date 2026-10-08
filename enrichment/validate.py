"""Validate enrichment output chunks against SPEC.md.

Usage: python enrichment/validate.py [chunk_NN ...]   (default: all chunks)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
KEYS = {
    "id": int, "age": int, "gender": str, "home_country": str, "home_city": str,
    "degree_level": str, "year_of_study": int, "languages": list,
    "research_interests": list, "career_goal": str, "hobbies": list,
    "work_experience": str, "enriched_about": str,
}
YEARS = {"Bachelor": (1, 3), "Master": (1, 2), "PhD": (1, 5)}


def check(name: str) -> list[str]:
    errs = []
    src = json.loads((ROOT / "input" / f"{name}.json").read_text())
    out_path = ROOT / "output" / f"{name}.json"
    if not out_path.exists():
        return [f"{name}: missing output"]
    try:
        out = json.loads(out_path.read_text())
    except json.JSONDecodeError as e:
        return [f"{name}: invalid JSON ({e})"]
    if [p["id"] for p in src] != [o.get("id") for o in out]:
        errs.append(f"{name}: ids do not match input order")
    src_by_id = {p["id"]: p for p in src}
    for o in out:
        pid = o.get("id")
        sp = src_by_id.get(pid, {})
        for k in ("degree_level", "home_country"):
            if k in sp and o.get(k) != sp[k]:
                errs.append(f"{name} id={pid}: {k} differs from pre-assigned value")
        if set(o) != set(KEYS):
            errs.append(f"{name} id={pid}: keys {sorted(set(o) ^ set(KEYS))}")
            continue
        for k, t in KEYS.items():
            if not isinstance(o[k], t) or (t is not int and not o[k]):
                errs.append(f"{name} id={pid}: bad {k}")
        if o["gender"] not in ("female", "male", "non-binary"):
            errs.append(f"{name} id={pid}: gender {o['gender']}")
        if o["degree_level"] not in YEARS:
            errs.append(f"{name} id={pid}: degree {o['degree_level']}")
        else:
            lo, hi = YEARS[o["degree_level"]]
            if not lo <= o["year_of_study"] <= hi:
                errs.append(f"{name} id={pid}: year_of_study {o['year_of_study']}")
        if not 18 <= o["age"] <= 38:
            errs.append(f"{name} id={pid}: age {o['age']}")
        if len(o["enriched_about"].split(". ")) < 3:
            errs.append(f"{name} id={pid}: enriched_about shorter than 3 sentences")
        if not 2 <= len(o["research_interests"]) <= 4:
            errs.append(f"{name} id={pid}: research_interests count")
    return errs


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in (ROOT / "input").glob("chunk_*.json"))
    all_errs = [e for n in names for e in check(n)]
    print("\n".join(all_errs[:50]) or f"OK: {len(names)} chunk(s) valid")
    sys.exit(1 if all_errs else 0)
