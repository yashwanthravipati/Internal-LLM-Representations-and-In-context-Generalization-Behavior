# Tokenization report: Qwen/Qwen3.5-9B-Base

Items are tokenized in context: rendered as the query of each template (`icl_geometry.tasks.templates`) after one demo line.

## Label sets

| Set | Labels | Token ids | OK |
|---|---|---|---|
| foo_bar | [' foo', ' bar'] | [14785, 3498] | True |
| dax_mip | [' dax', ' mip'] | [244107, 70279] | True |
| zip_zap | [' zip', ' zap'] | [10002, 31885] | True |

## Attribute words (leading space)

| Domain | Attribute | Value | Word | Token id |
|---|---|---|---|---|
| animals | class | mammal | mammals | 53702 |
| animals | class | mammal | fur | 17699 |
| animals | class | bird | bird | 11619 |
| animals | class | bird | birds | 19053 |
| animals | class | bird | feathers | 54020 |
| animals | class | (meaningful labels) | [' mammals', ' birds'] | [53702, 19053] |
| animals | domestication | domestic | domestic | 12363 |
| animals | domestication | domestic | pet | 6541 |
| animals | domestication | domestic | farm | 8520 |
| animals | domestication | domestic | tame | 79001 |
| animals | domestication | wild | wild | 8121 |
| animals | domestication | wild | jungle | 42943 |
| animals | domestication | wild | forest | 13245 |
| animals | domestication | (meaningful labels) | [' domestic', ' wild'] | [12363, 8121] |
| countries | continent | Europe | Europe | 4357 |
| countries | continent | Europe | European | 7277 |
| countries | continent | Asia | Asia | 13229 |
| countries | continent | Asia | Asian | 14115 |
| countries | continent | (meaningful labels) | [' Europe', ' Asia'] | [4357, 13229] |
| countries | coast | coastal | coast | 13255 |
| countries | coast | coastal | coastal | 33101 |
| countries | coast | coastal | sea | 9117 |
| countries | coast | coastal | ocean | 17415 |
| countries | coast | landlocked | inland | 73582 |
| countries | coast | landlocked | land | 4128 |
| countries | coast | (meaningful labels) | [' coastal', ' inland'] | [33101, 73582] |
| numbers | parity | even | even | 1442 |
| numbers | parity | odd | odd | 10016 |
| numbers | parity | (meaningful labels) | [' even', ' odd'] | [1442, 10016] |
| numbers | magnitude | small | small | 2526 |
| numbers | magnitude | small | low | 3238 |
| numbers | magnitude | small | less | 2599 |
| numbers | magnitude | large | large | 3349 |
| numbers | magnitude | large | big | 2330 |
| numbers | magnitude | large | high | 1496 |
| numbers | magnitude | large | more | 777 |
| numbers | magnitude | (meaningful labels) | [' small', ' large'] | [2526, 3349] |
| words | category | animal | animal | 9572 |
| words | category | animal | animals | 9605 |
| words | category | food | food | 3487 |
| words | category | food | foods | 14853 |
| words | category | food | eat | 7923 |
| words | category | (meaningful labels) | [' animal', ' food'] | [9572, 3487] |
| words | first_letter | b | B | 417 |
| words | first_letter | b | b | 292 |
| words | first_letter | p | P | 387 |
| words | first_letter | p | p | 280 |
| words | first_letter | (meaningful labels) | [' B', ' P'] | [417, 387] |

## Items

| Template | Bank | Items | 1 token | 2 tokens | 3+ tokens | Unclean boundary | Suffix changed |
|---|---|---|---|---|---|---|---|
| arrow | animals | 96 | 22 | 57 | 17 | 0 | 0 |
| arrow | categories | 970 | 220 | 583 | 167 | 0 | 0 |
| arrow | countries | 84 | 17 | 45 | 22 | 0 | 0 |
| arrow | numbers | 89 | 0 | 89 | 0 | 0 | 0 |
| arrow | words | 78 | 15 | 51 | 12 | 0 | 0 |
| io | animals | 96 | 37 | 52 | 7 | 0 | 0 |
| io | categories | 970 | 515 | 364 | 91 | 0 | 0 |
| io | countries | 84 | 71 | 9 | 4 | 0 | 0 |
| io | numbers | 89 | 0 | 89 | 0 | 0 | 0 |
| io | words | 78 | 44 | 28 | 6 | 0 | 0 |
