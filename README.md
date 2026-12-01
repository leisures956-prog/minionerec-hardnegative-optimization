# Semantic-ID Generative Recommendation

Reproduction and ablation study of Semantic-ID generative recommendation based on MiniOneRec.

## Overview

This project studies the effects of supervised fine-tuning, GRPO, constrained decoding, and hard-negative margin learning in generative recommendation.

Dataset:

- Amazon Industrial & Scientific
- Train: 36,259
- Validation: 4,532
- Test: 4,533

Model:

- Qwen2-0.5B-Instruct
- Semantic ID
- SFT
- GRPO
- Constrained Beam Search
- Hard Negative Mining
- First-Divergence Token Margin Loss

## Results

| Method | NDCG@10 | HR@10 | NDCG@50 | HR@50 |
|---|---:|---:|---:|---:|
| SFT | 0.03840 | 0.04522 | 0.04147 | 0.05934 |
| SFT + GRPO | **0.04397** | 0.04522 | **0.04643** | 0.05692 |
| SFT + Hard Negative | 0.03811 | 0.04500 | 0.04232 | **0.06442** |
| Hard Negative + GRPO | 0.02737 | 0.02868 | 0.03102 | 0.04589 |

Main findings:

- GRPO improved NDCG@10 by approximately 14.5% over SFT.
- Hard-negative training improved HR@50 by approximately 8.55%.
- Directly combining hard-negative training and GRPO caused policy degradation under the current sparse reward design.

## Project Pipeline

1. Semantic ID construction and collision resolution
2. SFT baseline training
3. Constrained Beam Search evaluation
4. GRPO optimization
5. Hard-negative mining
6. First-divergence Token Margin Loss
7. Ablation and failure analysis

## Reproducibility

Raw data, model checkpoints, optimizer states, logs, and generated outputs are intentionally excluded from this repository.

Configure the local model and dataset paths before running the scripts.

## Attribution

This project is based on the open-source MiniOneRec project. The upstream license is retained in this repository.

