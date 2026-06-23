# Encoder-Only Transformer for Relational Reasoning

A from-scratch PyTorch implementation of a bidirectional encoder-only Transformer trained to **rank the elements of a sequence using only self-attention** — benchmarked against MLP/RNN/LSTM baselines, dissected through attention visualization, and stress-tested on five out-of-distribution sets.

> Built as a project for **Epoch, the AI/ML club of IIT Hyderabad**.

## Problem

Given a sequence of 10 integers sampled uniformly from `[0, 999]`, predict the relative rank (0–9) of every element simultaneously:

```
Input:  [45, 12, 99, 31]
Output: [ 2,  0,  3,  1]   # 45 is 3rd-smallest, 12 is smallest, 99 is largest, 31 is 2nd-smallest
```

Ranking is a **global relational reasoning task** — a model can't determine an element's rank by looking at it in isolation; it has to compare it against every other element. That makes it a clean testbed for whether (and why) self-attention beats sequential processing at this kind of problem.

## Approach

1. **Baselines** — MLP, vanilla RNN, LSTM — to establish a performance floor and motivate the need for full pairwise comparison.
2. **Encoder-only Transformer, built from scratch** — manual multi-head scaled dot-product attention, sinusoidal positional encoding, pre-norm residual encoder layers. No causal mask: every position attends to every other position, since ranking is fundamentally a set operation.
3. **Attention visualization** — per-layer/per-head heatmaps, trained-vs-untrained comparison, and attention behavior on OOD inputs.
4. **Ablations + OOD evaluation** — positional encoding on/off, depth (1/2/4 layers), head count (1/2/4/8), input representation (categorical embedding vs. raw float vs. per-sequence z-score normalization), and five out-of-distribution test sets.

## Results

| Model | Parameters | Token Accuracy | Sequence Accuracy |
|---|---|---|---|
| MLP | 273,892 | 27.9% | 0.0% |
| RNN | 90,122 | 42.1% | 0.0% |
| LSTM | 164,618 | 40.3% | 0.1% |
| **Transformer (2 layers, 4 heads)** | 393,482 | **89.7%** | **37.9%** |

*Token accuracy* = % of individual rank predictions correct. *Sequence accuracy* = % of sequences where **all 10** ranks are correct — much stricter, and the metric that really tests whether the model solved the task end-to-end.

**Ablations** (test set):

| Factor | Finding |
|---|---|
| Positional encoding | ON: 90.7% tok / 45.5% seq → OFF: 72.4% / 10.7% — helps substantially even though ranking is theoretically permutation-invariant |
| Depth | 1L → 2L → 4L: 74.6% → 89.9% → 95.5% token acc (5.5% → 39.3% → 69.1% seq acc) — monotonic, suggesting ranking needs multi-hop reasoning |
| Attention heads | 1H → 8H: 84.6% → 91.1% token acc — more heads, more specialization |
| Input representation | Per-sequence z-score normalization (92.4%) > categorical embedding (89.8%) > raw float projection (67.1%) |

**Out-of-distribution:** all five OOD sets (ascending, descending, out-of-range values, negative values, constant sequences) collapsed to **exactly 10% token accuracy — random chance** — despite 89.7% in-distribution accuracy.

## Key findings

- **Bidirectional attention is the architectural advantage, not just more parameters.** The transformer beat the best baseline (RNN) by 2.1× on token accuracy and went from 0 to 379 fully-correct sequences out of 1,000, using only 2.4× the LSTM's parameter count. RNNs/LSTMs are structurally unable to compare a token against tokens that come later in the sequence in a single forward pass; bidirectional self-attention can.
- **Depth functions as multi-hop reasoning.** Ranking requires aggregating many pairwise comparisons into one consistent global order — each added layer brought a large, monotonic gain.
- **Representation mattered more than architecture tuning.** Per-sequence z-score normalization beat both learned embeddings and raw integers, because it directly aligns the input with what the model needs to compute: an element's position relative to the rest of its own sequence.
- **In-distribution accuracy ≠ generalization.** The model completely failed on every OOD case, collapsing to a constant prediction. Attention visualization showed it still produced *structured* (non-random) attention on these inputs — evidence it had learned a distribution-specific pattern-matching strategy, not a transferable sorting algorithm.

## Repo structure

```
.
├── notebook.ipynb            full pipeline: data → baselines → transformer → attention viz → ablations → OOD eval
├── data/
│   └── ranking_dataset.csv   10,000 synthetic sequences used to train/evaluate all models
├── report/                   detailed write-up (architecture rationale, full ablation analysis, discussion)
└── requirements.txt
```

## Tech stack

PyTorch (attention and encoder layers implemented from scratch — no `nn.Transformer` / `nn.MultiheadAttention`), NumPy, Pandas, Matplotlib, Seaborn.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The dataset (`data/ranking_dataset.csv`) is included in the repo — no extra setup needed.
