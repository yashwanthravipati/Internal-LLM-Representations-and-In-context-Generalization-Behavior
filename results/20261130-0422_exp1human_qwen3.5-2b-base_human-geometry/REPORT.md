# Experiment 1: human conceptual geometry (THINGS) vs the model (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-026), LLM layer chosen on the same data.** 17 categories with >= 10 THINGS items, 304 items, 544 tasks; 2 items left out as ambiguous. Noise ceiling rho 0.875.

Eq. 1 from human geometry: rho = 0.175 [-0.100, 0.395]; from the LLM's neutral states (layer 15): 0.437 [0.226, 0.598]; difference -0.262 [-0.453, -0.059].

## LLM geometry by layer

| representation   |   layer |   dim |   rho_within_m |
|:-----------------|--------:|------:|---------------:|
| human            |      -1 |    66 |          0.175 |
| llm              |       0 |  2048 |          0.3   |
| llm              |       1 |  2048 |          0.327 |
| llm              |       2 |  2048 |          0.277 |
| llm              |       3 |  2048 |          0.347 |
| llm              |       4 |  2048 |          0.322 |
| llm              |       5 |  2048 |          0.321 |
| llm              |       6 |  2048 |          0.346 |
| llm              |       7 |  2048 |          0.358 |
| llm              |       8 |  2048 |          0.369 |
| llm              |       9 |  2048 |          0.369 |
| llm              |      10 |  2048 |          0.368 |
| llm              |      11 |  2048 |          0.368 |
| llm              |      12 |  2048 |          0.376 |
| llm              |      13 |  2048 |          0.388 |
| llm              |      14 |  2048 |          0.402 |
| llm              |      15 |  2048 |          0.437 |
| llm              |      16 |  2048 |          0.363 |
| llm              |      17 |  2048 |          0.361 |
| llm              |      18 |  2048 |          0.341 |
| llm              |      19 |  2048 |          0.302 |
| llm              |      20 |  2048 |          0.3   |
| llm              |      21 |  2048 |          0.312 |
| llm              |      22 |  2048 |          0.311 |
| llm              |      23 |  2048 |          0.303 |
| llm              |      24 |  2048 |          0.337 |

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

