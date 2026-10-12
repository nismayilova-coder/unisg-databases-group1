# Search evaluation

10 test queries, model `all-MiniLM-L6-v2`. Relevant = meets every hard requirement in the query AND has a matching skill tag.

## Average precision

| setup | P@5 | P@10 | broke requirement (of 100) | off-topic |
|---|---|---|---|---|
| pure / original | 0.48 | 0.52 | 40 | 8 |
| pure / enriched | 0.66 | 0.61 | 34 | 5 |
| hybrid / original | 0.92 | 0.88 | 0 | 12 |
| hybrid / enriched | 0.94 | 0.93 | 0 | 7 |

## Precision@5 per query

| query | pure / original | pure / enriched | hybrid / original | hybrid / enriched |
|---|---|---|---|---|
| Computer Science student who knows Python | 0.6 | 0.8 | 1.0 | 1.0 |
| PhD student in Biology working on genetics | 0.0 | 0.2 | 1.0 | 1.0 |
| someone into natural language processing and chatbots | 0.2 | 0.4 | 0.2 | 0.4 |
| Master's student in Finance who does risk management | 0.4 | 1.0 | 1.0 | 1.0 |
| Design student doing UX research and user testing | 1.0 | 1.0 | 1.0 | 1.0 |
| Mechanical engineer interested in robotics | 0.8 | 1.0 | 1.0 | 1.0 |
| Data Science student from Germany who builds deep learning models | 0.0 | 0.0 | 1.0 | 1.0 |
| Marketing student skilled in SEO and social media who speaks Spanish | 0.0 | 0.6 | 1.0 | 1.0 |
| Environmental scientist working with GIS and maps | 1.0 | 1.0 | 1.0 | 1.0 |
| Economics bachelor student into econometrics and causal inference | 0.8 | 0.6 | 1.0 | 1.0 |
