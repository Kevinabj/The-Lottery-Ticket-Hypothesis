# The Lottery Ticket Hypothesis

A reproduction of key results from [Frankle & Carlin (2019), "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks"](https://arxiv.org/abs/1803.03635).

## Overview

The Lottery Ticket Hypothesis states that large neural networks contain sparse subnetworks — called **"winning tickets"** — that, when trained in isolation from their original random initialization, can match the full network's performance. This project reproduces three of the paper's core figures on the MNIST dataset using the LeNet-300-100 architecture.

The central question explored: **Is the original random initialization the key ingredient, or is the sparse structure alone sufficient?**

## Results Reproduced

| Figure | Description |
|--------|-------------|
| Figure 1 | Early-stop iteration and accuracy vs. percent of weights remaining |
| Figure 3 | Test accuracy curves during training at varying sparsity levels |
| Figure 4 | One-shot vs. iterative pruning comparison |

## Key Findings

- **Winning tickets outperform random reinitialization** at all tested sparsity levels (by 0.1–0.6% accuracy), confirming the hypothesis.
- **The original initialization matters** — the sparse architecture alone is not sufficient; winning tickets rely on their specific starting weights.
- **Iterative pruning > one-shot pruning** — iteratively training and pruning 20% of weights per round discovers better subnetworks than pruning in a single step.
- **Extreme sparsity**: At very high sparsity, randomly reinitialized networks fail to train effectively while winning tickets remain competitive.

## Architecture & Dataset

- **Dataset**: MNIST (55k train / 5k validation / 10k test)
- **Model**: LeNet-300-100 (fully connected, ~267k parameters)
- **Pruning**: Magnitude-based, layer-wise (20% per round, 10% for the output layer)

## Setup

### Requirements

```bash
pip install torch torchvision numpy matplotlib
```

### Running the Notebook

```bash
jupyter notebook TicketHypothesis.ipynb
```

The notebook offers three experiment modes depending on available compute:

| Mode | Runtime | Description |
|------|---------|-------------|
| `FAST` | ~1 hour | Quick results with reduced iterations |
| `MEDIUM` | ~1.5 hours | Balanced quality and speed |
| `IMPROVED` | ~2.5–3 hours | Closest reproduction to the original paper |

## Project Structure

```
The-Lottery-Ticket-Hypothesis/
├── TicketHypothesis.ipynb   # Main notebook with all experiments
├── FoIL Project Report.pdf  # Full written report
└── README.md
```

## Notebook Sections

1. **Data Loading** — MNIST dataset preparation
2. **LeNet Architecture** — Model definition and parameter analysis
3. **Pruning** — Magnitude-based pruning utilities
4. **Training Infrastructure** — Training loops and metric tracking
5. **Experiment Configuration** — Mode selection (FAST / MEDIUM / IMPROVED)
6. **Figure 3 Experiment** — Accuracy curves at different sparsity levels
7. **Figures 1 & 4 Experiments** — Early stopping and pruning strategy comparison
8. **Results Summary** — Aggregated results and initial analysis
9. **Critical Analysis** — Discussion of findings and limitations
10. **Conclusion** — Reproduction summary

## Reference

```bibtex
@inproceedings{frankle2019lottery,
  title     = {The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks},
  author    = {Frankle, Jonathan and Carlin, Michael},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}
```
