# Experiment 1: Sorscher theory with a sequence prior (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method B).** P(correct) = Phi(alpha SNR + order terms + label intercepts). Behavior: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (test, 89280 prompts). SNR: `results/20261130-1726_exp1_qwen3.5-2b-base_analysis-c2be3d`, representation full, layer 9.

## Prediction of the LLM's answers (fitted on val, evaluated on test)

| model          |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:---------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| theory         |  -0.8496 |  0.2248 |             0.745  |  0.633  |     -1.2014 |     -0.4978 |
| theory_alpha   |  -0.5081 |  0.1673 |             0.7543 |  0.7234 |     -0.651  |     -0.3651 |
| order          |  -0.4329 |  0.1375 |             0.8136 |  0.8049 |     -0.5206 |     -0.3452 |
| theory + order |  -0.421  |  0.1336 |             0.8128 |  0.8236 |     -0.5118 |     -0.3302 |

Log-likelihood gain per prompt, theory + order over order alone (D-023 P6-B): +0.0119 [+0.0077, +0.0156], p = 0.0005. Theory + order over theory_alpha (secondary): +0.0871 [+0.0803, +0.0943].

Converged (largest gradient below 1e-6 per prompt): {'theory': True, 'theory_alpha': True, 'order': True, 'theory + order': True}; failed parameter-bootstrap refits, dropped from the CIs: {'theory_alpha': 0, 'theory + order': 0}.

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
|   2 | breaks           | 14880 |            0.672 |                    0.077 |                          0.299 |                   0.663 |                            0.663 |
|   2 | continues        | 14880 |            0.126 |                    0.077 |                          0.299 |                   0.135 |                            0.136 |
|   2 | none             | 14880 |            0.378 |                    0.077 |                          0.299 |                   0.193 |                            0.228 |
|   4 | none             | 44640 |            0.118 |                    0.031 |                          0.219 |                   0.193 |                            0.172 |

## Task level

| model          |   rho_within_m_soft_error |   mae_error |
|:---------------|--------------------------:|------------:|
| theory         |                     0.384 |       0.202 |
| theory_alpha   |                     0.384 |       0.107 |
| order          |                   nan     |       0.083 |
| theory + order |                     0.384 |       0.072 |

![calibration](exp1_sequence_theory.png)

