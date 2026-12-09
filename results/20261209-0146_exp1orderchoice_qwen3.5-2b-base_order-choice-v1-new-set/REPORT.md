# Observer-chosen demo orders (v1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-039 part B).** The observer predicts each order's lean from the label sequence alone and never sees the answer. 95% category-bootstrap intervals (1000 draws).

| rule                      |   accuracy |   ci_low |   ci_high |   n_prompts |
|:--------------------------|-----------:|---------:|----------:|------------:|
| all 70 orders             |     0.8532 |   0.7757 |    0.9139 |       16800 |
| 10 most neutral orders    |     0.9108 |   0.8347 |    0.9632 |        2400 |
| 10 most biased orders     |     0.7712 |   0.7114 |    0.8267 |        2400 |
| single most neutral order |     0.8083 |   0.6958 |    0.9011 |         240 |
| evidence-aligned order    |     0.9667 |   0.895  |    1      |         240 |

| rule                      | minus         |   difference |   ci_low |   ci_high |
|:--------------------------|:--------------|-------------:|---------:|----------:|
| 10 most neutral orders    | all 70 orders |       0.0576 |   0.0387 |    0.0804 |
| 10 most biased orders     | all 70 orders |      -0.082  |  -0.1236 |   -0.046  |
| single most neutral order | all 70 orders |      -0.0449 |  -0.1202 |    0.0138 |
| evidence-aligned order    | all 70 orders |       0.1135 |   0.0457 |    0.2009 |

The observer's own guess (geometry alone) is right on 0.971.

Neutral orders: ['FSSSFFFS', 'FFSSSFFS', 'FFFSSSFS', 'FFSSFFSS', 'FSSFFFSS', 'FFFSSFSS', 'FFFSFSSS', 'FFSFFSSS', 'FSFFFSSS', 'SFFSFSSF']

Most biased orders: ['FFFFSSSS', 'SFSFSFSF', 'SFFSFSFS', 'SFSFFSFS', 'SFSFSFFS', 'FFFSSSSF', 'FFSSSSFF', 'FSSSSFFF', 'SSSSFFFF', 'FSFSFSFS']

![order choice](order_choice.png)

