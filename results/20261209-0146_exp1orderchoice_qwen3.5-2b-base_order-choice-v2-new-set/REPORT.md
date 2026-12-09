# Observer-chosen demo orders (v2, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-039 part B).** The observer predicts each order's lean from the label sequence alone and never sees the answer. 95% category-bootstrap intervals (1000 draws).

| rule                      |   accuracy |   ci_low |   ci_high |   n_prompts |
|:--------------------------|-----------:|---------:|----------:|------------:|
| all 70 orders             |     0.8532 |   0.7757 |    0.9139 |       16800 |
| 10 most neutral orders    |     0.9017 |   0.8202 |    0.9587 |        2400 |
| 10 most biased orders     |     0.7    |   0.6287 |    0.7647 |        2400 |
| single most neutral order |     0.9042 |   0.8146 |    0.9698 |         240 |
| evidence-aligned order    |     0.9667 |   0.895  |    1      |         240 |

| rule                      | minus         |   difference |   ci_low |   ci_high |
|:--------------------------|:--------------|-------------:|---------:|----------:|
| 10 most neutral orders    | all 70 orders |       0.0485 |   0.0301 |    0.0668 |
| 10 most biased orders     | all 70 orders |      -0.1532 |  -0.182  |   -0.1259 |
| single most neutral order | all 70 orders |       0.051  |   0.0127 |    0.0772 |
| evidence-aligned order    | all 70 orders |       0.1135 |   0.0457 |    0.2009 |

The observer's own guess (geometry alone) is right on 0.971.

Neutral orders: ['SSSFFFSF', 'SSFFFSSF', 'SFFFSSSF', 'SSFFSSFF', 'SFFSSSFF', 'SSSFFSFF', 'SSSFSFFF', 'SSFSSFFF', 'SFSSSFFF', 'FSSFSFFS']

Most biased orders: ['FSFFFSSS', 'FSFSFSFS', 'FSSFSFSF', 'FSFSSFSF', 'FSFSFSSF', 'SSSFFFFS', 'SSFFFFSS', 'SFFFFSSS', 'FFFFSSSS', 'SFSFSFSF']

![order choice](order_choice.png)

