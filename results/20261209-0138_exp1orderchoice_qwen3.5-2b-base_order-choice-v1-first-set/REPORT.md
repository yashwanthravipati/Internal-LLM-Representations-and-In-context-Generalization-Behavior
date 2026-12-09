# Observer-chosen demo orders (v1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-039 part B).** The observer predicts each order's lean from the label sequence alone and never sees the answer. 95% category-bootstrap intervals (1000 draws).

| rule                      |   accuracy |   ci_low |   ci_high |   n_prompts |
|:--------------------------|-----------:|---------:|----------:|------------:|
| all 70 orders             |     0.8679 |   0.816  |    0.9164 |       16800 |
| 10 most neutral orders    |     0.9092 |   0.8487 |    0.9608 |        2400 |
| 10 most biased orders     |     0.7817 |   0.7303 |    0.8281 |        2400 |
| single most neutral order |     0.8042 |   0.7188 |    0.8959 |         240 |
| evidence-aligned order    |     0.9875 |   0.9619 |    1      |         240 |

| rule                      | minus         |   difference |   ci_low |   ci_high |
|:--------------------------|:--------------|-------------:|---------:|----------:|
| 10 most neutral orders    | all 70 orders |       0.0413 |   0.0244 |    0.0576 |
| 10 most biased orders     | all 70 orders |      -0.0863 |  -0.1287 |   -0.0426 |
| single most neutral order | all 70 orders |      -0.0637 |  -0.1171 |   -0.0028 |
| evidence-aligned order    | all 70 orders |       0.1196 |   0.077  |    0.1714 |

The observer's own guess (geometry alone) is right on 0.983.

Neutral orders: ['FSSSFFFS', 'FFSSSFFS', 'FFFSSSFS', 'FFSSFFSS', 'FSSFFFSS', 'FFFSSFSS', 'FFFSFSSS', 'FFSFFSSS', 'FSFFFSSS', 'SFFSFSSF']

Most biased orders: ['FFFFSSSS', 'SFSFSFSF', 'SFFSFSFS', 'SFSFFSFS', 'SFSFSFFS', 'FFFSSSSF', 'FFSSSSFF', 'FSSSSFFF', 'SSSSFFFF', 'FSFSFSFS']

![order choice](order_choice.png)

