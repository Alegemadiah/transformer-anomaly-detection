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
```

---

## Experimental Results

### Benchmark Performance (from Paper, at FPR = 0.5%)

| Dataset | Model | Precision | Recall | F1-score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SGCC** | SVM | 0.907 | 0.613 | 0.731 | 0.800 |
| **SGCC** | Wide & Deep CNN | 0.929 | 0.812 | 0.867 | 0.889 |
| **SGCC** | LSTM | 0.932 | 0.863 | 0.896 | 0.911 |
| **SGCC** | CNN-LSTM | 0.934 | 0.887 | 0.910 | 0.922 |
| **SGCC** | Autoencoder | 0.937 | 0.925 | 0.931 | 0.939 |
| **SGCC** | **Transformer (Ours)** | **0.939** | **0.963** | **0.951** | **0.956** |
| **LEAD1.0** | SVM | 0.900 | 0.562 | 0.692 | 0.778 |
| **LEAD1.0** | Wide & Deep CNN | 0.928 | 0.800 | 0.859 | 0.883 |
| **LEAD1.0** | LSTM | 0.930 | 0.825 | 0.874 | 0.894 |
| **LEAD1.0** | CNN-LSTM | 0.933 | 0.875 | 0.903 | 0.917 |
| **LEAD1.0** | Autoencoder | 0.935 | 0.900 | 0.917 | 0.928 |
| **LEAD1.0** | **Transformer (Ours)** | **0.938** | **0.950** | **0.944** | **0.950** |

### Saved Empirical Artifacts

Detailed evaluation logs and raw test predictions from our PyTorch reproduction runs are stored in the `Results/` directory:
- **SGCC:** [`Results/fullres_paper_table4_20261214_211322/table4_comparison.json`](Results/fullres_paper_table4_20261214_211322/table4_comparison.json) | [`test_predictions.csv`](Results/fullres_paper_table4_20261214_211322/test_predictions.csv)
- **LEAD1.0:** [`Results/fullres_lead1_table4_20261214_212152/lead1_results.json`](Results/fullres_lead1_table4_20261214_212152/lead1_results.json) | [`test_predictions.csv`](Results/fullres_lead1_table4_20261214_212152/test_predictions.csv)

### Visual Results

#### ROC & Precision-Recall Curves
<img src="https://raw.githubusercontent.com/madmadiah/transformer-anomaly-detection/main/figures/pure_empirical_roc_pr.png" width="100%" alt="ROC and PR Curves">

#### Ablation Study (With vs. Without Synthesized Anomalies)
<img src="https://raw.githubusercontent.com/madmadiah/transformer-anomaly-detection/main/figures/figure5_ablation_performance.png" width="100%" alt="Ablation Study">

---

## Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Preprocess SGCC dataset:**
   ```bash
   python src/prepare_sgcc.py
   ```

3. **Train the model:**
   ```bash
   # On SGCC dataset
   python src/train_weekly_transformer.py

   # On LEAD1.0 dataset
   python src/train_lead1.py
   ```

4. **Evaluate & generate plots:**
   ```bash
   python src/full_res.py
   python src/plot_ablation.py
   python src/plot_roc_pr.py
   ```

---

## Citation

If you find this implementation or the original methodology useful, please cite the original paper:

```bibtex
@article{mu2023detecting,
  title={Detecting anomalous electricity consumption with transformer and synthesized anomalies},
  author={Mu, Tianshi and Yu, Yun and Feng, Guocong and Luo, Huan and Yang, Hang},
  journal={PeerJ Computer Science},
  volume={9},
  pages={e1721},
  year={2023},
  publisher={PeerJ Inc.},
  doi={10.7717/peerj-cs.1721}
}
```

---

## Author

**Mehdi Ahmadi**  
- **GitHub:** [@alegemadiah](https://github.com/alegemadiah)  
- **Telegram:** [@alegemadiah](https://t.me/alegemadiah)
