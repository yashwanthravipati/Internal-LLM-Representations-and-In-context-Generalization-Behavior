# Experiment 1, D-023 P2: the demo-order effect (Qwen/Qwen3.5-9B-Base)

Behavior: `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9` (test, 89280 prompts). Nothing is selected on these data.

At m = 2: accuracy when the answer continues an alternating or blocked label sequence minus when it breaks one = **+0.355** [+0.326, +0.382] (category bootstrap, 2000 draws); one-sided within-task permutation p = 0.00010 (10000 permutations, 29760 prompts).

## Accuracy by demo order (category-bootstrap 95% CIs)

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.551 |  7440 |    0.519 |     0.585 |
|   2 | alternating | continues        |      0.797 |  7440 |    0.77  |     0.824 |
|   2 | blocked     | breaks           |      0.47  |  7440 |    0.43  |     0.514 |
|   2 | blocked     | continues        |      0.933 |  7440 |    0.914 |     0.953 |
|   2 | other       | none             |      0.693 | 14880 |    0.668 |     0.719 |
|   4 | other       | none             |      0.96  | 44640 |    0.949 |     0.969 |

## By pair type

| pair_type            |   m | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|:---------------------|----:|:-----------------|-----------:|------:|---------:|----------:|
| animate vs inanimate |   2 | breaks           |      0.514 |  4800 |    0.463 |     0.56  |
| animate vs inanimate |   2 | continues        |      0.866 |  4800 |    0.845 |     0.89  |
| animate vs inanimate |   2 | none             |      0.685 |  4800 |    0.655 |     0.717 |
| animate vs inanimate |   4 | none             |      0.965 | 14400 |    0.95  |     0.978 |
| other unrelated      |   2 | breaks           |      0.516 |  7040 |    0.482 |     0.553 |
| other unrelated      |   2 | continues        |      0.871 |  7040 |    0.855 |     0.886 |
| other unrelated      |   2 | none             |      0.704 |  7040 |    0.675 |     0.735 |
| other unrelated      |   4 | none             |      0.971 | 21120 |    0.961 |     0.979 |
| related              |   2 | breaks           |      0.491 |  3040 |    0.44  |     0.544 |
| related              |   2 | continues        |      0.849 |  3040 |    0.822 |     0.872 |
| related              |   2 | none             |      0.678 |  3040 |    0.633 |     0.717 |
| related              |   4 | none             |      0.926 |  9120 |    0.895 |     0.949 |

