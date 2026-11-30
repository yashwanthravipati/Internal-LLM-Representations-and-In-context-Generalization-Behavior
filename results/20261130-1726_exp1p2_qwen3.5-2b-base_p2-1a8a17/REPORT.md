# Experiment 1, D-023 P2: the demo-order effect (Qwen/Qwen3.5-2B-Base)

Behavior: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (test, 89280 prompts). Nothing is selected on these data.

At m = 2: accuracy when the answer continues an alternating or blocked label sequence minus when it breaks one = **+0.545** [+0.522, +0.569] (category bootstrap, 2000 draws); one-sided within-task permutation p = 0.00010 (10000 permutations, 29760 prompts).

## Accuracy by demo order (category-bootstrap 95% CIs)

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.235 |  7440 |    0.209 |     0.26  |
|   2 | alternating | continues        |      0.882 |  7440 |    0.864 |     0.899 |
|   2 | blocked     | breaks           |      0.422 |  7440 |    0.394 |     0.448 |
|   2 | blocked     | continues        |      0.865 |  7440 |    0.839 |     0.889 |
|   2 | other       | none             |      0.622 | 14880 |    0.602 |     0.643 |
|   4 | other       | none             |      0.882 | 44640 |    0.859 |     0.902 |

## By pair type

| pair_type            |   m | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|:---------------------|----:|:-----------------|-----------:|------:|---------:|----------:|
| animate vs inanimate |   2 | breaks           |      0.337 |  4800 |    0.315 |     0.358 |
| animate vs inanimate |   2 | continues        |      0.875 |  4800 |    0.839 |     0.904 |
| animate vs inanimate |   2 | none             |      0.621 |  4800 |    0.596 |     0.646 |
| animate vs inanimate |   4 | none             |      0.891 | 14400 |    0.865 |     0.913 |
| other unrelated      |   2 | breaks           |      0.337 |  7040 |    0.314 |     0.358 |
| other unrelated      |   2 | continues        |      0.879 |  7040 |    0.861 |     0.897 |
| other unrelated      |   2 | none             |      0.632 |  7040 |    0.608 |     0.657 |
| other unrelated      |   4 | none             |      0.896 | 21120 |    0.872 |     0.919 |
| related              |   2 | breaks           |      0.295 |  3040 |    0.267 |     0.324 |
| related              |   2 | continues        |      0.861 |  3040 |    0.84  |     0.88  |
| related              |   2 | none             |      0.601 |  3040 |    0.567 |     0.631 |
| related              |   4 | none             |      0.835 |  9120 |    0.799 |     0.868 |

