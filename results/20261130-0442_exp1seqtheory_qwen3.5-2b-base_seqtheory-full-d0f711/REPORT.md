# Experiment 1: Sorscher theory with a sequence prior (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method B).** P(correct) = Phi(alpha SNR + order terms + label intercepts). Behavior: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (val, 83616 prompts). SNR: `results/20261130-0421_exp1_qwen3.5-2b-base_exploratory`, representation full, layer 9.

## Out-of-fold prediction of the LLM's answers (folds = category pairs)

| model          |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:---------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| theory         |  -0.869  |  0.2338 |             0.7343 |  0.6211 |     -1.1963 |     -0.494  |
| theory_alpha   |  -0.5179 |  0.1719 |             0.7437 |  0.7219 |     -0.6476 |     -0.3694 |
| order          |  -0.4424 |  0.1416 |             0.8042 |  0.8045 |     -0.5305 |     -0.3414 |
| theory + order |  -0.4318 |  0.1382 |             0.8052 |  0.8209 |     -0.5203 |     -0.3304 |

Log-likelihood gain per prompt, theory + order over order alone (D-023 P6-B): +0.0106 [+0.0081, +0.0131], p = 0.0005. Theory + order over theory_alpha (secondary): +0.0862 [+0.0805, +0.0927].

Converged (largest gradient below 1e-6 per prompt): {'theory_alpha': True, 'theory + order': True}; failed parameter-bootstrap refits, dropped from the CIs: {'theory_alpha': 0, 'theory + order': 0}; failed fold fits: {'theory': 0, 'theory_alpha': 0, 'order': 0, 'theory + order': 0}.

## Parameters (full-data fit, category-bootstrap 95% CI)

| model          | parameter             |   estimate |   ci_low |   ci_high |
|:---------------|:----------------------|-----------:|---------:|----------:|
| theory_alpha   | alpha                 |      0.479 |    0.373 |     0.625 |
| theory_alpha   | beta_bar              |      0.116 |   -0.099 |     0.285 |
| theory_alpha   | beta_foo              |     -0.546 |   -0.751 |    -0.333 |
| theory_alpha   | beta_zap              |      0.224 |    0.081 |     0.366 |
| theory_alpha   | beta_zip              |     -0.824 |   -0.95  |    -0.686 |
| theory + order | alpha                 |      0.399 |    0.323 |     0.501 |
| theory + order | gamma_alt_continues   |      0.294 |    0.204 |     0.401 |
| theory + order | gamma_alt_breaks      |     -1.495 |   -1.597 |    -1.4   |
| theory + order | gamma_block_continues |      0.499 |    0.389 |     0.602 |
| theory + order | gamma_block_breaks    |     -1.223 |   -1.345 |    -1.106 |
| theory + order | gamma_last_correct    |     -0.134 |   -0.182 |    -0.074 |
| theory + order | beta_bar              |      0.572 |    0.379 |     0.747 |
| theory + order | beta_foo              |     -0.671 |   -0.936 |    -0.403 |
| theory + order | beta_zap              |      0.293 |    0.101 |     0.481 |
| theory + order | beta_zip              |     -0.988 |   -1.154 |    -0.807 |

## Calibration: observed vs predicted error

|   m | pattern_answer   |     n |   observed_error |   predicted_error_theory |   predicted_error_theory_alpha |   predicted_error_order |   predicted_error_theory + order |
|----:|:-----------------|------:|-----------------:|-------------------------:|-------------------------------:|------------------------:|---------------------------------:|
|   2 | breaks           | 14880 |            0.661 |                    0.077 |                          0.299 |                   0.663 |                            0.663 |
|   2 | continues        | 14880 |            0.137 |                    0.077 |                          0.299 |                   0.135 |                            0.136 |
|   2 | none             | 14880 |            0.378 |                    0.077 |                          0.299 |                   0.193 |                            0.228 |
|   4 | none             | 38976 |            0.121 |                    0.033 |                          0.228 |                   0.193 |                            0.179 |

## Task level

| model          |   rho_within_m_soft_error |   mae_error |
|:---------------|--------------------------:|------------:|
| theory         |                     0.348 |       0.211 |
| theory_alpha   |                     0.349 |       0.108 |
| order          |                    -0.064 |       0.081 |
| theory + order |                     0.348 |       0.072 |

![calibration](exp1_sequence_theory.png)

