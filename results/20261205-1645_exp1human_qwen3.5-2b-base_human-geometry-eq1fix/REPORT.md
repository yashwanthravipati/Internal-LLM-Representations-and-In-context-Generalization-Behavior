# Experiment 1: human conceptual geometry (THINGS) vs the model (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-026).** 17 categories with >= 10 THINGS items, 304 items, 544 tasks; 2 items left out as ambiguous. Noise ceiling rho 0.848.

Eq. 1 from human geometry: rho = 0.239 [-0.030, 0.444]; from the LLM's neutral states (layer 15): 0.445 [0.286, 0.578]; difference -0.206 [-0.384, -0.057].

## LLM geometry by layer

| representation   |   layer |   dim |   rho_within_m |
|:-----------------|--------:|------:|---------------:|
| human            |      -1 |    66 |          0.239 |
| llm              |       0 |  2048 |          0.316 |
| llm              |       1 |  2048 |          0.357 |
| llm              |       2 |  2048 |          0.307 |
| llm              |       3 |  2048 |          0.398 |
| llm              |       4 |  2048 |          0.388 |
| llm              |       5 |  2048 |          0.396 |
| llm              |       6 |  2048 |          0.397 |
| llm              |       7 |  2048 |          0.415 |
| llm              |       8 |  2048 |          0.415 |
| llm              |       9 |  2048 |          0.416 |
| llm              |      10 |  2048 |          0.414 |
| llm              |      11 |  2048 |          0.414 |
| llm              |      12 |  2048 |          0.42  |
| llm              |      13 |  2048 |          0.428 |
| llm              |      14 |  2048 |          0.433 |
| llm              |      15 |  2048 |          0.445 |
| llm              |      16 |  2048 |          0.406 |
| llm              |      17 |  2048 |          0.391 |
| llm              |      18 |  2048 |          0.393 |
| llm              |      19 |  2048 |          0.371 |
| llm              |      20 |  2048 |          0.369 |
| llm              |      21 |  2048 |          0.381 |
| llm              |      22 |  2048 |          0.385 |
| llm              |      23 |  2048 |          0.38  |
| llm              |      24 |  2048 |          0.403 |

## Model-human representational similarity by layer

|   layer |   rsa_spearman |
|--------:|---------------:|
|       0 |          0.059 |
|       1 |          0.066 |
|       2 |          0.047 |
|       3 |          0.111 |
|       4 |          0.251 |
|       5 |          0.322 |
|       6 |          0.349 |
|       7 |          0.336 |
|       8 |          0.337 |
|       9 |          0.336 |
|      10 |          0.328 |
|      11 |          0.293 |
|      12 |          0.304 |
|      13 |          0.293 |
|      14 |          0.278 |
|      15 |          0.271 |
|      16 |          0.263 |
|      17 |          0.21  |
|      18 |          0.237 |
|      19 |          0.296 |
|      20 |          0.281 |
|      21 |          0.263 |
|      22 |          0.264 |
|      23 |          0.316 |
|      24 |          0.287 |

Categories: bird, body part, clothing, container, dessert, dish, drink, fruit, insect, instrument, kitchenware, mammal, tool, toy, vegetable, vehicle, weapon.

![human geometry](exp1_human_geometry.png)

