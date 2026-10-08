# Profile enrichment spec

Each input chunk `enrichment/input/chunk_NN.json` holds 100 base profiles
(`id, name, about, field, skills`, plus pre-assigned `degree_level` and `home_country` from `assign.py`). The matching output
`enrichment/output/chunk_NN.json` is a JSON list with one object per input
profile, same order, containing ONLY these keys:

| key | type | notes |
|---|---|---|
| `id` | int | copied from input |
| `age` | int | 18-38, consistent with degree level (Bachelor mostly 18-24, Master 22-30, PhD 25-38) |
| `gender` | string | `"female"`, `"male"` or `"non-binary"` (non-binary rare, ~2%); consistent with the first name where plausible |
| `home_country` | string | copied from input (pre-assigned) |
| `home_city` | string | a real city in `home_country` |
| `degree_level` | string | copied from input (pre-assigned) |
| `year_of_study` | int | 1-3 Bachelor, 1-2 Master, 1-5 PhD |
| `languages` | list[str] | 1-4 spoken languages, realistic for home country (most also speak English) |
| `research_interests` | list[str] | 2-4 specific research topics fitting `field` and `skills`, written as natural phrases (e.g. "fairness in credit-scoring models"), not just skill tags |
| `career_goal` | string | one short phrase, e.g. "data scientist at a healthcare startup" |
| `hobbies` | list[str] | 2-3 hobbies |
| `work_experience` | string | one short phrase, e.g. "6-month internship at a Zurich fintech", or "none yet" |
| `enriched_about` | string | 3-5 sentence first-person-free bio (same third-person-less style as `about`, no name) that weaves together the original `about`, the research interests, home country and goals. IMPORTANT: describe skills mostly with paraphrases/synonyms (e.g. "natural language processing" instead of "nlp", "building predictive models" instead of "machine-learning"), not the raw skill tags, so semantic search stays meaningfully different from keyword search. |

All values are fictional. Keep everything internally consistent with the
profile's `field` and `skills`, and make profiles varied (no repeated
template sentences across profiles).

Every profile gets the same level of detail: a bio of 3-5 full sentences and
specific research interests, from the first profile in a chunk to the last.
