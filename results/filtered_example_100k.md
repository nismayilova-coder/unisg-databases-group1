# Filtered search example (100k)

Query: **PhD student in biology**, exact search.


## No filter

| # | Field | Degree | Age | Distance |
|---|---|---|---|---|
| 1 | Life physical / social science technician | Graduate | 36 | 0.410 |
| 2 | Life physical / social science technician | Graduate | 32 | 0.434 |
| 3 | Medical scientist | Bachelor | 35 | 0.437 |
| 4 | Medical scientist | Graduate | 50 | 0.439 |
| 5 | Teaching assistant | Bachelor | 26 | 0.442 |

## WHERE degree_level = 'Graduate'

| # | Field | Degree | Age | Distance |
|---|---|---|---|---|
| 1 | Life physical / social science technician | Graduate | 36 | 0.410 |
| 2 | Life physical / social science technician | Graduate | 32 | 0.434 |
| 3 | Medical scientist | Graduate | 50 | 0.439 |
| 4 | Biological scientist | Graduate | 53 | 0.448 |
| 5 | Medical scientist | Graduate | 41 | 0.457 |
