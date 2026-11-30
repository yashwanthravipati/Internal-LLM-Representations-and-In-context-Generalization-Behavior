# Experiment 1, D-023 P2: the demo-order effect (Qwen/Qwen3.5-2B-Base)

Behavior: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (val, 83616 prompts). Nothing is selected on these data.

At m = 2: accuracy when the answer continues an alternating or blocked label sequence minus when it breaks one = **+0.524** [+0.500, +0.548] (category bootstrap, 2000 draws); one-sided within-task permutation p = 0.00010 (10000 permutations, 29760 prompts).

## Accuracy by demo order (category-bootstrap 95% CIs)

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.252 |  7440 |    0.224 |     0.283 |
|   2 | alternating | continues        |      0.866 |  7440 |    0.848 |     0.884 |
|   2 | blocked     | breaks           |      0.426 |  7440 |    0.401 |     0.45  |
|   2 | blocked     | continues        |      0.86  |  7440 |    0.837 |     0.883 |
|   2 | other       | none             |      0.622 | 14880 |    0.6   |     0.648 |
|   4 | other       | none             |      0.879 | 38976 |    0.854 |     0.901 |

## By pair type

| pair_type            |   m | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|:---------------------|----:|:-----------------|-----------:|------:|---------:|----------:|
| animate vs inanimate |   2 | breaks           |      0.344 |  4800 |    0.321 |     0.37  |
| animate vs inanimate |   2 | continues        |      0.871 |  4800 |    0.844 |     0.895 |
| animate vs inanimate |   2 | none             |      0.632 |  4800 |    0.606 |     0.658 |
| animate vs inanimate |   4 | none             |      0.892 | 13248 |    0.868 |     0.915 |
| other unrelated      |   2 | breaks           |      0.354 |  7040 |    0.328 |     0.382 |
| other unrelated      |   2 | continues        |      0.864 |  7040 |    0.845 |     0.882 |
| other unrelated      |   2 | none             |      0.627 |  7040 |    0.602 |     0.659 |
| other unrelated      |   4 | none             |      0.89  | 18048 |    0.861 |     0.915 |
| related              |   2 | breaks           |      0.294 |  3040 |    0.27  |     0.323 |
| related              |   2 | continues        |      0.848 |  3040 |    0.823 |     0.871 |
| related              |   2 | none             |      0.595 |  3040 |    0.563 |     0.63  |
| related              |   4 | none             |      0.832 |  7680 |    0.793 |     0.865 |

