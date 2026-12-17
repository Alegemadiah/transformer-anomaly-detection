# Transformer-Based Anomalous Electricity Consumption Detection

Unofficial PyTorch implementation and experimental reproduction of the paper:

> **Detecting anomalous electricity consumption with transformer and synthesized anomalies**  
> Tianshi Mu, Yun Yu, Guocong Feng, Huan Luo, Hang Yang  
> *PeerJ Computer Science*, 9:e1721, December 2023.  
> **DOI:** [10.7717/peerj-cs.1721](https://doi.org/10.7717/peerj-cs.1721)

---

## Overview

Non-technical losses (such as electricity theft and unauthorized usage) represent a major challenge for power utilities. This repository implements a **Transformer-based binary classifier** paired with a **synthetic anomaly generation pipeline** to mitigate severe class imbalance in smart meter time-series data.

### Key Components
- **Synthetic Anomaly Generation:** Augments imbalanced training sets with three types of anomalies:
  1. *Point anomalies:* Sudden spikes or dips based on global mean/std.
  2. *Contextual anomalies:* Deviations relative to local subsequence statistics.
  3. *Collective anomalies:* Blended subsequences with shifted distributions.
- **Model Architecture:** A stack of $N$ identical Transformer encoder blocks (Multi-Head Self-Attention, Layer Normalization, Point-wise FFN) followed by a Global Average Pooling (GAP) and MLP classification head.

---

## Datasets

Experiments are conducted on two public benchmarks. Due to file size and licensing, raw datasets are **not** included in this repository. Please download them from their official sources and place them inside the `data/` directory.

1. **SGCC (State Grid Corporation of China)**
   - Daily electricity consumption of 42,372 customers (365-day sequences used).
   - Source: [ElectricityTheftDetection (GitHub)](https://github.com/henryRDlab/ElectricityTheftDetection)
2. **LEAD1.0**
   - Hourly commercial building electricity consumption from 1,413 smart meters (360-hour sequences used).
   - Source: [LEAD Dataset (GitHub)](https://github.com/samy101/lead-dataset)

---

## Repository Structure

```text
transformer-anomaly-detection/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── prepare_sgcc.py                               # SGCC preprocessing & 80/20 split generator
│   ├── train_weekly_transformer.py                   # Transformer training pipeline (SGCC)
│   ├── train_lead1.py                                # Transformer training pipeline (LEAD1.0)
│   ├── full_res.py                                   # Full-resolution evaluation script
│   ├── plot_ablation.py                              # Generates ablation study plots
│   └── plot_roc_pr.py                                # Generates ROC and PR curves
├── data/
│   └── README.md                                     # Instructions for downloading datasets
├── Results/
│   ├── fullres_lead1_table4_20261214_212152/
│   │   ├── lead1_results.json                        # LEAD1.0 evaluation metrics
│   │   └── test_predictions.csv                      # LEAD1.0 test set predictions
│   └── fullres_paper_table4_20261214_211322/
│       ├── table4_comparison.json                    # SGCC evaluation & Table 4 comparison
│       └── test_predictions.csv                      # SGCC test set predictions
└── figures/
    ├── figure5_ablation_performance.png              # Ablation study visualization
    └── pure_empirical_roc_pr.png                     # ROC & PR curves visualization
---

## Author

**Mehdi Ahmadi**  
- **GitHub:** [@madmadiah](https://github.com/madmadiah)  
- **Telegram:** [@alegemadiah](https://t.me/alegemadiah)
