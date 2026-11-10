# Knowledge check: Qwen/Qwen3.5-2B-Base

Run: `results/20261110-0511_t013_qwen3.5-2b-base_knowledge`. Pass rule: strict (correct in every phrasing/order/foil).

| Bank | Attribute | Items | Pass (strict) | Question accuracy |
|---|---|---|---|---|
| animals | class | 96 | 0.95 | 0.97 |
| animals | domestication | 96 | 0.79 | 0.88 |
| categories | category | 970 | 0.61 | 0.91 |
| countries | coast | 84 | 0.27 | 0.60 |
| countries | continent | 84 | 0.83 | 0.88 |
| words | category | 78 | 0.44 | 0.72 |
| words | first_letter | 78 | 1.00 | 1.00 |

## Exp 1: items passing per category

| Category | Pass | Items |
|---|---|---|
| bird | 40 | 45 |
| body part | 7 | 33 |
| building | 19 | 32 |
| clothing | 18 | 32 |
| container | 8 | 29 |
| dessert | 13 | 32 |
| device | 6 | 29 |
| dish | 22 | 30 |
| drink | 27 | 30 |
| fish | 29 | 38 |
| flower | 34 | 38 |
| footwear | 5 | 20 |
| fruit | 34 | 38 |
| furniture | 7 | 30 |
| gem | 11 | 24 |
| herb | 9 | 19 |
| insect | 11 | 32 |
| instrument | 27 | 30 |
| kitchenware | 17 | 30 |
| landform | 21 | 29 |
| mammal | 38 | 46 |
| metal | 11 | 24 |
| profession | 16 | 39 |
| reptile | 18 | 24 |
| tool | 15 | 30 |
| toy | 10 | 25 |
| tree | 29 | 35 |
| vegetable | 15 | 36 |
| vehicle | 24 | 35 |
| weapon | 27 | 30 |
| weather | 23 | 26 |

## Exp 2: items passing both attributes, per cell

**animals:** bird/domestic: 16/16, bird/wild: 16/30, mammal/domestic: 19/20, mammal/wild: 25/30

**countries:** Asia/coastal: 0/29, Asia/landlocked: 7/10, Europe/coastal: 0/30, Europe/landlocked: 13/15

**words:** animal/b: 3/19, animal/p: 2/20, food/b: 15/19, food/p: 14/20

