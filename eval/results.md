# Retrieval evaluation results

Eval-set: 21 labeled queries (19 EN, 2 RU). Metrics computed at top-5.

### Attraction retrieval — baseline (all POI types)  (n=18 запросов)

| Method | P@5 | R@5 | MRR |
|--------|------|------|-----|
| BM25 | 0.111 | 0.113 | 0.287 |
| Dense | 0.178 | 0.166 | 0.269 |
| **Hybrid** | 0.211 | 0.204 | 0.363 |


### Attraction retrieval — hotels excluded (ablation)  (n=18 запросов)

| Method | P@5 | R@5 | MRR |
|--------|------|------|-----|
| BM25 | 0.122 | 0.124 | 0.315 |
| Dense | 0.189 | 0.194 | 0.282 |
| **Hybrid** | 0.211 | 0.204 | 0.363 |


### Restaurant retrieval  (n=6 запросов)

| Method | P@5 | R@5 | MRR |
|--------|------|------|-----|
| BM25 | 0.000 | 0.000 | 0.000 |
| Dense | 0.133 | 0.133 | 0.167 |
| **Hybrid** | 0.067 | 0.067 | 0.083 |
