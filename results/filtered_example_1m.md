# Filtered search example (1m)

Query: **PhD student in biology**, exact search.


## No filter

| # | Field | Degree | Age | Distance |
|---|---|---|---|---|
| 1 | Biological scientist | High school | 93 | 0.393 |
| 2 | No occupation | Bachelor | 23 | 0.406 |
| 3 | Life physical / social science technician | Graduate | 62 | 0.407 |
| 4 | Life physical / social science technician | Graduate | 36 | 0.410 |
| 5 | Biological scientist | Bachelor | 50 | 0.412 |

## WHERE degree_level = 'Graduate'

| # | Field | Degree | Age | Distance |
|---|---|---|---|---|
| 1 | Life physical / social science technician | Graduate | 62 | 0.407 |
| 2 | Life physical / social science technician | Graduate | 36 | 0.410 |
| 3 | Teaching assistant | Graduate | 39 | 0.420 |
| 4 | Teaching assistant | Graduate | 32 | 0.422 |
| 5 | Teaching assistant | Graduate | 32 | 0.423 |
