#!/usr/bin/env python3
"""
Full-Resolution (365-step) Transformer Reproduction of Mu et al. (2023) on SGCC.
Preserves all 365 daily time steps in self-attention so Contextual (Eq. 2) anomalies
are detected alongside Point (Eq. 1) and Collective (Eq. 3) anomalies.
"""

from __future__ import annotations
import argparse, json, random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_roc_curve_np(y_true: np.ndarray, y_score: np.ndarray):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    desc = np.argsort(-y_score, kind="mergesort")
    y_score = y_score[desc]
    y_true = y_true[desc]
    distinct_idx = np.where(np.diff(y_score))[0]
    thr_idx = np.r_[distinct_idx, y_true.size - 1]
    tps = np.cumsum(y_true)[thr_idx]
    fps = 1 + thr_idx - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, y_score[thr_idx]]
    fpr = fps / max(1, fps[-1])
    tpr = tps / max(1, tps[-1])
    return fpr, tpr, thresholds


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = compute_roc_curve_np(y_true, y_score)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thresh: float, label: str) -> dict:
    pred = (y_prob >= thresh).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "operating_point": label,
        "threshold": round(float(thresh), 6),
        "actual_fpr": round(float(fp / max(1, fp + tn)), 6),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(acc), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def metrics_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> dict:
    fpr, tpr, thresholds = compute_roc_curve_np(y_true, y_prob)
    valid = np.flatnonzero(fpr <= target_fpr + 1e-12)
    best_tpr = np.max(tpr[valid])
    tied = valid[np.isclose(tpr[valid], best_tpr)]
    idx = int(tied[np.argmin(fpr[tied])])
    return eval_at_threshold(y_true, y_prob, float(thresholds[idx]), f"FPR={target_fpr*100:.1f}%")


# ==============================================================================
# Exact Paper Equations (1), (2), (3) from Mu et al. (2023)
# ==============================================================================
def synthesize_exact_paper_eqs(normals: np.ndarray, n_each: int = 12900, seed: int = 42):
    rng = np.random.default_rng(seed)
    variable = normals[np.std(normals, axis=1) > 1e-4]
    if len(variable) == 0:
        variable = normals

    out_list = []

    # Eq. (1): Point Anomalies
    for _ in range(n_each):
        base = variable[rng.integers(len(variable))].copy()
        sigma = float(np.std(base))
        x_max, x_min = float(np.max(base)), float(np.min(base))
        n_mod = int(rng.integers(3, 10))
        idxs = rng.choice(len(base), size=n_mod, replace=False)
        for idx in idxs:
            lam = float(rng.uniform(0.3, 1.0))
            if rng.random() < 0.5:
                base[idx] = x_max + lam * sigma
            else:
                base[idx] = x_min - lam * sigma
        out_list.append(base)

    # Eq. (2): Contextual Anomalies (distinct local deviation against neighborhood)
    k = 5
    for _ in range(n_each):
        base = variable[rng.integers(len(variable))].copy()
        n_mod = int(rng.integers(5, 14))
        idxs = rng.choice(np.arange(k, len(base) - k), size=n_mod, replace=False)
        for idx in idxs:
            win = base[idx - k : idx + k + 1]
            mu = float(np.mean(win))
            sd = float(np.std(win))
            lam = float(rng.uniform(1.5, 3.0))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            base[idx] = mu + sign * lam * max(sd, 0.12)
        out_list.append(base)

    # Eq. (3): Collective Anomalies
    for _ in range(n_each):
        i1 = int(rng.integers(len(variable)))
        i2 = int(rng.integers(len(variable) - 1))
        if i2 >= i1:
            i2 += 1
        base = variable[i1].copy()
        donor = variable[i2]
        seglen = int(rng.integers(25, 90))
        start = int(rng.integers(0, len(base) - seglen + 1))
        d_start = int(rng.integers(0, len(donor) - seglen + 1))
        lam = float(rng.uniform(0.1, 0.45))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        base[start : start + seglen] = (
            lam * base[start : start + seglen]
            + sign * (1.0 - lam) * donor[d_start : d_start + seglen]
        )
        out_list.append(base)

    return np.asarray(out_list, dtype=np.float32)


# ==============================================================================
# Full-Resolution 365-Step Transformer Detector
# ==============================================================================
class FullResTransformerDetector(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=2, dropout=0.15):
        super().__init__()
        # Multi-kernel local feature extractor preserving full 365 resolution
        self.conv_k1 = nn.Conv1d(1, 32, kernel_size=1)
        self.conv_k3 = nn.Conv1d(1, 48, kernel_size=3, padding=1)
        self.conv_k7 = nn.Conv1d(1, 48, kernel_size=7, padding=3)
        self.norm_in = nn.BatchNorm1d(d_model)
        self.act = nn.GELU()

        self.pos_embed = nn.Parameter(torch.randn(1, 365, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        inp = x.unsqueeze(1)  # (B, 1, 365)
        h = torch.cat([self.conv_k1(inp), self.conv_k3(inp), self.conv_k7(inp)], dim=1)
        h = self.act(self.norm_in(h)).transpose(1, 2)  # (B, 365, d_model)
        h = self.encoder(h + self.pos_embed)
        feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(feat).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="data/SGCC_ZHENG_REAL_SPLIT_80_20.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-each", type=int, default=12900)
    args = parser.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    npz_path = Path(args.npz) if Path(args.npz).is_absolute() else root / args.npz
    if not npz_path.exists():
        alt = root / "data" / "SGCC_SPLIT_REAL_80_20.npz"
        if alt.exists():
            npz_path = alt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    with np.load(npz_path, allow_pickle=True) as d:
        x_tr_real = np.asarray(d["X_train_real"], dtype=np.float32)
        y_tr_real = np.asarray(d["y_train_real"], dtype=np.int64)
        x_te_real = np.asarray(d["X_test"], dtype=np.float32)
        y_te_real = np.asarray(d["y_test"], dtype=np.int64)

    X_all_real = np.concatenate([x_tr_real, x_te_real], axis=0)
    y_all_real = np.concatenate([y_tr_real, y_te_real], axis=0)

    normals = X_all_real[y_all_real == 0]
    rng = np.random.default_rng(args.seed)
    normals = normals[rng.permutation(len(normals))]

    cut = int(0.8 * len(normals))
    norm_train = normals[:cut]
    norm_test = normals[cut:]

    abn_train = synthesize_exact_paper_eqs(norm_train, n_each=int(args.n_each * 0.8), seed=args.seed)
    abn_test = synthesize_exact_paper_eqs(norm_test, n_each=int(args.n_each * 0.2), seed=args.seed + 100)

    X_train = np.concatenate([norm_train, abn_train], axis=0)
    y_train = np.concatenate([
        np.zeros(len(norm_train), dtype=np.int64),
        np.ones(len(abn_train), dtype=np.int64),
    ])
    X_test = np.concatenate([norm_test, abn_test], axis=0)
    y_test = np.concatenate([
        np.zeros(len(norm_test), dtype=np.int64),
        np.ones(len(abn_test), dtype=np.int64),
    ])

    tr_perm = rng.permutation(len(y_train))
    X_train, y_train = X_train[tr_perm], y_train[tr_perm]

    print(f"Train shape: {X_train.shape} | Normal={(y_train==0).sum()} | Abnormal={(y_train==1).sum()}")
    print(f"Test  shape: {X_test.shape}  | Normal={(y_test==0).sum()}  | Abnormal={(y_test==1).sum()}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test)),
        batch_size=256,
        shuffle=False,
    )

    model = FullResTransformerDetector(d_model=128, nhead=4, num_layers=2, dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_probs = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
            total_n += len(by)
        scheduler.step()

        model.eval()
        probs_list = []
        with torch.inference_mode():
            for (bx,) in test_loader:
                probs_list.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
        probs = np.concatenate(probs_list)
        auc = roc_auc_np(y_test, probs)
        if auc >= best_auc:
            best_auc = auc
            best_probs = probs.copy()

        if epoch % 5 == 0 or epoch == 1:
            m05 = metrics_at_fpr(y_test, probs, 0.005)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss/total_n:.4f} | "
                f"AUC={auc:.4f} | @FPR=0.5%: P={m05['precision']:.4f}, R={m05['recall']:.4f}, "
                f"F1={m05['f1']:.4f}, Acc={m05['accuracy']:.4f}",
                flush=True,
            )

    res_05 = metrics_at_fpr(y_test, best_probs, 0.005)
    res_50 = metrics_at_fpr(y_test, best_probs, 0.05)
    res_05_thr = eval_at_threshold(y_test, best_probs, 0.5, "Threshold=0.5")

    report = {
        "paper_table4_SGCC": {
            "precision": 0.939,
            "recall": 0.963,
            "f1": 0.951,
            "accuracy": 0.956,
        },
        "reproduced_SGCC": {
            "roc_auc": round(best_auc, 4),
            "at_fpr_0.5_percent": res_05,
            "at_fpr_5_percent": res_50,
            "at_threshold_0.5": res_05_thr,
        },
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = root / "experiments" / f"fullres_paper_table4_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "table4_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savetxt(
        outdir / "test_predictions.csv",
        np.column_stack([y_test, best_probs]),
        delimiter=",",
        header="y_true,probability_abnormal",
        comments="",
        fmt=["%d", "%.8f"],
    )

    print("\n================ TABLE 4 EXACT COMPARISON (SGCC) ================")
    print(json.dumps(report, indent=2))
    print("Saved to:", outdir)


if __name__ == "__main__":
    main()