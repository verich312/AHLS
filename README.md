# Adaptive Hypergraph Learning with Long-Short Range Interactions for Brain-Cognitive Network Classification

## Overview

Human cognition relies on higher-order interactions across multiple brain regions through dynamic synchronization. Conventional methods, including deep convolutional models and pairwise graph neural networks, face two challenges in brain network analysis. First, they often reduce complex neural synergies to pairwise connections, limiting their ability to capture higher-order dependencies among brain regions. Second, they often overlook the hierarchical modular organization of brain dynamics, in which functional segregation supports local short-range connections and functional integration supports global long-range connections.

Inspired by these mechanisms, we propose **AHLS**, an adaptive hypergraph learning method that models long- and short-range interactions. AHLS makes three contributions.

1. **Adaptive hyperedge learning.** Feature-driven mask generation with an overlap penalty learns sample-specific hyperedges with low redundancy. After training, we aggregate soft masks across samples to obtain a unified hypergraph structure.
2. **Long- and short-range interaction modeling.** From the perspective of cognitive decoupling, adaptive walks separately capture short-range interactions within modules and long-range interactions across modules.
3. **Adaptive hyperedge weighting.** Self-attention aggregates node features within each hyperedge to generate its weight.

Experiments on ABIDE, HCP-100, and TLAE show that AHLS achieves state-of-the-art performance on classification tasks involving cognitive functions and brain diseases.

## AHLS

[![AHLS architecture showing dynamic hyperedge generation and weighting, short- and long-range adaptive walks, and the classification head](figure/Model2.png)](figure/Model2.pdf)

## Dataset

We conducted experiments on [ABIDE](http://preprocessed-connectomes-project.github.io/), [HCP-100](https://www.nature.com/articles/s41467-024-54472-y), and [TLAE](https://www.nature.com/articles/s41467-021-22202-3).

## Dependencies

AHLS requires Python >= 3.9 and PyTorch >= 2.3.0. The [dependency file](requirement.txt) specifies the CUDA 12.1 build of PyTorch. The training code also uses Weights & Biases for offline logging.

```bash
python -m pip install -r requirement.txt
```

## Usage

### ABIDE
```bash
python -m AHLS model=ahls dataset=ABIDE
```
