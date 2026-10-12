# Search evaluation

15 test queries, model `all-MiniLM-L6-v2`. Relevant = meets every hard requirement in the query AND has a matching skill tag.

## Average precision

| setup | P@5 | P@10 | broke requirement (of 150) | off-topic | no result |
|---|---|---|---|---|---|
| keyword / original | 0.55 | 0.56 | 55 | 11 | 0 |
| keyword / enriched | 0.73 | 0.68 | 35 | 13 | 0 |
| keyword+filters / enriched | 0.88 | 0.89 | 0 | 16 | 0 |
| vector / original | 0.57 | 0.61 | 45 | 13 | 0 |
| vector / enriched | 0.76 | 0.72 | 37 | 5 | 0 |
| vector / profile | 0.80 | 0.78 | 28 | 5 | 0 |
| vector+filters / original | 0.91 | 0.89 | 0 | 17 | 0 |
| vector+filters / enriched | 0.96 | 0.95 | 0 | 7 | 0 |
| vector+filters / profile | 0.97 | 0.97 | 0 | 5 | 0 |
| fused+filters / enriched | 0.97 | 0.95 | 0 | 8 | 0 |
| fused+filters / profile | 1.00 | 1.00 | 0 | 0 | 0 |

## Precision@5 per query

Q1: Computer Science student who knows Python  
Q2: PhD student in Biology working on genetics  
Q3: someone into natural language processing and chatbots  
Q4: Master's student in Finance who does risk management  
Q5: Design student doing UX research and user testing  
Q6: Mechanical engineer interested in robotics  
Q7: Data Science student from Germany who builds deep learning models  
Q8: Marketing student skilled in SEO and social media who speaks Spanish  
Q9: Environmental scientist working with GIS and maps  
Q10: Economics bachelor student into econometrics and causal inference  
Q11: someone who teaches computers to understand human language  
Q12: Finance master's student who measures and hedges potential losses  
Q13: Mechanical engineering student building autonomous machines  
Q14: Psychology student who writes questionnaires for studies  
Q15: Computer Science student who protects systems from hackers  

| setup | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Q11 | Q12 | Q13 | Q14 | Q15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyword / original | 0.8 | 0.0 | 1.0 | 0.6 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.4 | 1.0 | 0.4 | 1.0 | 0.8 | 0.2 |
| keyword / enriched | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.2 | 1.0 | 0.6 | 1.0 | 0.6 | 0.8 | 0.8 | 0.8 |
| keyword+filters / enriched | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6 | 1.0 | 0.8 | 0.6 | 1.0 | 0.6 | 0.8 | 1.0 | 0.8 |
| vector / original | 0.6 | 0.0 | 0.2 | 0.4 | 1.0 | 0.8 | 0.0 | 0.0 | 1.0 | 0.8 | 0.8 | 0.2 | 1.0 | 0.8 | 1.0 |
| vector / enriched | 0.8 | 0.2 | 0.4 | 1.0 | 1.0 | 1.0 | 0.0 | 0.6 | 1.0 | 0.6 | 1.0 | 0.8 | 1.0 | 1.0 | 1.0 |
| vector / profile | 1.0 | 0.4 | 0.6 | 1.0 | 1.0 | 1.0 | 0.4 | 0.8 | 1.0 | 0.2 | 1.0 | 0.6 | 1.0 | 1.0 | 1.0 |
| vector+filters / original | 1.0 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8 | 0.8 | 1.0 | 0.8 | 1.0 |
| vector+filters / enriched | 1.0 | 1.0 | 0.4 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| vector+filters / profile | 1.0 | 1.0 | 0.6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| fused+filters / enriched | 1.0 | 1.0 | 0.8 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| fused+filters / profile | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
