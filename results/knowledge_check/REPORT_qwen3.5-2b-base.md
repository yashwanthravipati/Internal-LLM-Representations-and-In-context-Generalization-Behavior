# Knowledge check: Qwen/Qwen3.5-2B-Base

Run: `results/20261110-1757_t013_qwen3.5-2b-base_knowledge`. Pass rule (D-020): Exp 1, at least 10 of 12 questions correct; Exp 2, correct in both phrasings after removing each question template's answer bias. Strict = every raw question correct, for reference.

| Bank | Attribute | Items | Pass | Pass (strict) | Question accuracy |
|---|---|---|---|---|---|
| animals | class | 96 | 1.00 | 0.95 | 0.97 |
| animals | domestication | 96 | 0.84 | 0.79 | 0.88 |
| categories | category | 970 | 0.85 | 0.61 | 0.91 |
| countries | coast | 84 | 0.82 | 0.27 | 0.60 |
| countries | continent | 84 | 0.94 | 0.83 | 0.88 |
| words | category | 78 | 0.81 | 0.44 | 0.72 |
| words | first_letter | 78 | 1.00 | 1.00 | 1.00 |

## Exp 2: answer bias per question template

Bias in nats toward the value in `toward`, balanced over the two true values; it is subtracted before the pass rule.

| bank      | attribute     |   phrasing | toward   |   bias |   accuracy |
|:----------|:--------------|-----------:|:---------|-------:|-----------:|
| animals   | class         |          0 | bird     |  -1.34 |       0.95 |
| animals   | class         |          1 | bird     |   0.36 |       1    |
| animals   | domestication |          0 | domestic |   0.38 |       0.92 |
| animals   | domestication |          1 | domestic |   0.11 |       0.83 |
| countries | continent     |          0 | Asia     |  -1.19 |       0.93 |
| countries | continent     |          1 | Asia     |  -1.05 |       0.83 |
| countries | coast         |          0 | coastal  |  -3.35 |       0.3  |
| countries | coast         |          1 | coastal  |   0.09 |       0.89 |
| words     | category      |          0 | animal   |   0.95 |       0.87 |
| words     | category      |          1 | animal   |  -1.87 |       0.56 |
| words     | first_letter  |          0 | b        |   0.95 |       1    |
| words     | first_letter  |          1 | b        |   0.1  |       1    |

## Exp 1: items passing per category

| Category | Pass | Items |
|---|---|---|
| bird | 44 | 45 |
| body part | 21 | 33 |
| building | 27 | 32 |
| clothing | 31 | 32 |
| container | 23 | 29 |
| dessert | 24 | 32 |
| device | 13 | 29 |
| dish | 29 | 30 |
| drink | 29 | 30 |
| fish | 37 | 38 |
| flower | 38 | 38 |
| footwear | 11 | 20 |
| fruit | 37 | 38 |
| furniture | 16 | 30 |
| gem | 20 | 24 |
| herb | 12 | 19 |
| insect | 25 | 32 |
| instrument | 29 | 30 |
| kitchenware | 24 | 30 |
| landform | 28 | 29 |
| mammal | 44 | 46 |
| metal | 20 | 24 |
| profession | 34 | 39 |
| reptile | 20 | 24 |
| tool | 22 | 30 |
| toy | 17 | 25 |
| tree | 32 | 35 |
| vegetable | 29 | 36 |
| vehicle | 32 | 35 |
| weapon | 30 | 30 |
| weather | 25 | 26 |

## Exp 2: items passing both attributes, per cell

**animals:** bird/domestic: 14/16, bird/wild: 22/30, mammal/domestic: 18/20, mammal/wild: 27/30

**countries:** Asia/coastal: 18/29, Asia/landlocked: 10/10, Europe/coastal: 26/30, Europe/landlocked: 11/15

**words:** animal/b: 16/19, animal/p: 15/20, food/b: 15/19, food/p: 17/20

