# Experiment 1: human conceptual geometry (THINGS) vs the model (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-026), LLM layer chosen on the same data.** 17 categories with >= 10 THINGS items, 304 items, 544 tasks; 2 items left out as ambiguous. Noise ceiling rho 0.875.

Eq. 1 from human geometry: rho = 0.221 [-0.053, 0.434]; from the LLM's neutral states (layer 15): 0.483 [0.290, 0.621]; difference -0.262 [-0.449, -0.068].

## LLM geometry by layer

| representation   |   layer |   dim |   rho_within_m |
|:-----------------|--------:|------:|---------------:|
| human            |      -1 |    66 |          0.221 |
| llm              |       0 |  2048 |          0.308 |
| llm              |       1 |  2048 |          0.341 |
| llm              |       2 |  2048 |          0.289 |
| llm              |       3 |  2048 |          0.372 |
| llm              |       4 |  2048 |          0.354 |
| llm              |       5 |  2048 |          0.359 |
| llm              |       6 |  2048 |          0.389 |
| llm              |       7 |  2048 |          0.399 |
| llm              |       8 |  2048 |          0.412 |
| llm              |       9 |  2048 |          0.416 |
| llm              |      10 |  2048 |          0.419 |
| llm              |      11 |  2048 |          0.422 |
| llm              |      12 |  2048 |          0.432 |
| llm              |      13 |  2048 |          0.447 |
| llm              |      14 |  2048 |          0.459 |
| llm              |      15 |  2048 |          0.483 |
| llm              |      16 |  2048 |          0.401 |
| llm              |      17 |  2048 |          0.392 |
| llm              |      18 |  2048 |          0.372 |
| llm              |      19 |  2048 |          0.328 |
| llm              |      20 |  2048 |          0.328 |
| llm              |      21 |  2048 |          0.346 |
| llm              |      22 |  2048 |          0.344 |
| llm              |      23 |  2048 |          0.332 |
| llm              |      24 |  2048 |          0.383 |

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

