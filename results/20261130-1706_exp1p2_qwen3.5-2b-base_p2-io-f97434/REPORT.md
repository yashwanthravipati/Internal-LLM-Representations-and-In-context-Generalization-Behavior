# Experiment 1, D-023 P2: the demo-order effect (Qwen/Qwen3.5-2B-Base)

Behavior: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b` (test, 23040 prompts). Nothing is selected on these data.

At m = 2: accuracy when the answer continues an alternating or blocked label sequence minus when it breaks one = **+0.649** [+0.617, +0.680] (category bootstrap, 2000 draws); one-sided within-task permutation p = 0.00010 (10000 permutations, 7680 prompts).

## Accuracy by demo order (category-bootstrap 95% CIs)

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.157 |  1920 |    0.128 |     0.191 |
|   2 | alternating | continues        |      0.935 |  1920 |    0.916 |     0.954 |
|   2 | blocked     | breaks           |      0.353 |  1920 |    0.322 |     0.383 |
|   2 | blocked     | continues        |      0.873 |  1920 |    0.842 |     0.903 |
|   2 | other       | none             |      0.631 |  3840 |    0.604 |     0.657 |
|   4 | other       | none             |      0.874 | 11520 |    0.845 |     0.903 |

## By pair type

| pair_type            |   m | pattern_answer   |   accuracy |    n |   ci_low |   ci_high |
|:---------------------|----:|:-----------------|-----------:|-----:|---------:|----------:|
| animate vs inanimate |   2 | breaks           |      0.274 | 1056 |    0.229 |     0.312 |
| animate vs inanimate |   2 | continues        |      0.917 | 1056 |    0.876 |     0.946 |
| animate vs inanimate |   2 | none             |      0.654 | 1056 |    0.612 |     0.694 |
| animate vs inanimate |   4 | none             |      0.906 | 3168 |    0.867 |     0.935 |
| other unrelated      |   2 | breaks           |      0.257 | 2112 |    0.222 |     0.295 |
| other unrelated      |   2 | continues        |      0.901 | 2112 |    0.877 |     0.925 |
| other unrelated      |   2 | none             |      0.633 | 2112 |    0.602 |     0.661 |
| other unrelated      |   4 | none             |      0.886 | 6336 |    0.856 |     0.915 |
| related              |   2 | breaks           |      0.22  |  672 |    0.171 |     0.278 |
| related              |   2 | continues        |      0.894 |  672 |    0.865 |     0.929 |
| related              |   2 | none             |      0.588 |  672 |    0.543 |     0.633 |
| related              |   4 | none             |      0.788 | 2016 |    0.73  |     0.839 |

