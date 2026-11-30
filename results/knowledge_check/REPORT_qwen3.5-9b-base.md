# Knowledge check: Qwen/Qwen3.5-9B-Base

Run: `results/20261130-0426_t013_qwen3.5-9b-base_knowledge`. Pass rule (D-020): Exp 1, at least 10 of 12 questions correct; Exp 2, correct in both phrasings after removing each question template's answer bias. Strict = every raw question correct, for reference.

| Bank | Attribute | Items | Pass | Pass (strict) | Question accuracy |
|---|---|---|---|---|---|
| animals | class | 96 | 0.99 | 0.91 | 0.95 |
| animals | domestication | 96 | 0.66 | 0.50 | 0.74 |
| categories | category | 970 | 0.83 | 0.69 | 0.91 |
| countries | coast | 84 | 0.95 | 0.42 | 0.64 |
| countries | continent | 84 | 0.95 | 0.94 | 0.97 |
| words | category | 78 | 0.90 | 0.58 | 0.78 |
| words | first_letter | 78 | 1.00 | 1.00 | 1.00 |

## Exp 2: answer bias per question template

Bias in nats toward the value in `toward`, balanced over the two true values; it is subtracted before the pass rule.

| bank      | attribute     |   phrasing | toward   |   bias |   accuracy |
|:----------|:--------------|-----------:|:---------|-------:|-----------:|
| animals   | class         |          0 | bird     |   0.08 |       1    |
| animals   | class         |          1 | bird     |   0.58 |       0.91 |
| animals   | domestication |          0 | domestic |   0.86 |       0.86 |
| animals   | domestication |          1 | domestic |  -0.83 |       0.62 |
| countries | continent     |          0 | Asia     |   1.16 |       1    |
| countries | continent     |          1 | Asia     |   0.27 |       0.94 |
| countries | coast         |          0 | coastal  |  -1.38 |       0.87 |
| countries | coast         |          1 | coastal  |  -1.54 |       0.42 |
| words     | category      |          0 | animal   |  -0.51 |       0.95 |
| words     | category      |          1 | animal   |  -1.74 |       0.6  |
| words     | first_letter  |          0 | b        |   0.2  |       1    |
| words     | first_letter  |          1 | b        |   0.2  |       1    |

## Exp 1: items passing per category

| Category | Pass | Items |
|---|---|---|
| bird | 45 | 45 |
| body part | 22 | 33 |
| building | 30 | 32 |
| clothing | 18 | 32 |
| container | 29 | 29 |
| dessert | 32 | 32 |
| device | 1 | 29 |
| dish | 30 | 30 |
| drink | 24 | 30 |
| fish | 37 | 38 |
| flower | 38 | 38 |
| footwear | 10 | 20 |
| fruit | 36 | 38 |
| furniture | 13 | 30 |
| gem | 21 | 24 |
| herb | 18 | 19 |
| insect | 4 | 32 |
| instrument | 30 | 30 |
| kitchenware | 28 | 30 |
| landform | 27 | 29 |
| mammal | 45 | 46 |
| metal | 13 | 24 |
| profession | 36 | 39 |
| reptile | 22 | 24 |
| tool | 30 | 30 |
| toy | 24 | 25 |
| tree | 33 | 35 |
| vegetable | 34 | 36 |
| vehicle | 33 | 35 |
| weapon | 29 | 30 |
| weather | 16 | 26 |

## Exp 2: items passing both attributes, per cell

**animals:** bird/domestic: 10/16, bird/wild: 18/30, mammal/domestic: 14/20, mammal/wild: 21/30

**countries:** Asia/coastal: 27/29, Asia/landlocked: 10/10, Europe/coastal: 26/30, Europe/landlocked: 13/15

**words:** animal/b: 15/19, animal/p: 19/20, food/b: 17/19, food/p: 19/20

