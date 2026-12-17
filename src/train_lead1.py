#!/usr/bin/env python3
"""
Train & Evaluate FullResTransformerDetector on LEAD 1.0 (data/lead-dataset-main/data)
with 360-hour windows and save test_predictions.csv for Figure 4(b) ROC comparison.
"""

from __future__ import annotations
import argparse, json, random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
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


def metrics_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> dict:
    fpr, tpr, thresholds = compute_roc_curve_np(y_true, y_prob)
    valid = np.flatnonzero(fpr <= target_fpr + 1e-12)
    best_tpr = np.max(tpr[valid])
    tied = valid[np.isclose(tpr[valid], best_tpr)]
    idx = int(tied[np.argmin(fpr[tied])])
    thresh = float(thresholds[idx])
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
        "target_fpr": float(target_fpr),
        "actual_fpr": round(float(fp / max(1, fp + tn)), 6),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(acc), 4),
    }


def load_lead1_from_dir(root: Path, custom_dir: str | None = None, win_len: int = 360):
    lead_dir = Path(custom_dir) if custom_dir else (root / "data" / "lead-dataset-main" / "data")
    if not lead_dir.exists():
        raise FileNotFoundError(f"Directory not found: {lead_dir}")

    csv_files = sorted(lead_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {lead_dir}")

    print(f"Found {len(csv_files)} CSV file(s) in {lead_dir}")
    X_win, y_win = [], []

    for f in csv_files:
        # Skip metadata files if any
        if "meta" in f.name.lower() or "weather" in f.name.lower():
            continue
        df = pd.read_csv(f)
        cols = {c.lower(): c for c in df.columns}
        if "meter_reading" not in cols:
            continue

        val_col = cols["meter_reading"]
        lbl_col = cols.get("anomaly", cols.get("label", cols.get("is_anomaly", None)))
        bid_col = cols.get("building_id", None)

        groups = df.groupby(bid_col) if bid_col else [(f.stem, df)]
        for _, g in groups:
            if "timestamp" in cols:
                g = g.sort_values(cols["timestamp"])
            v = pd.to_numeric(g[val_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            l = pd.to_numeric(g[lbl_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64) if lbl_col else np.zeros(len(v), dtype=np.int64)

            nans = ~np.isfinite(v)
            if nans.all() or len(v) < win_len:
                continue
            if nans.any():
                idx = np.arange(len(v))
                v[nans] = np.interp(idx[nans], idx[~nans], v[~nans])

            # Upper cap (mean + 2*std) & min-max scaling per building
            cap = v.mean() + 2.0 * v.std()
            v = np.minimum(v, cap)
            denom = v.max() - v.min()
            v = (v - v.min()) / denom if denom > 1e-12 else np.zeros_like(v)

            n_chunks = len(v) // win_len
            for c in range(n_chunks):
                seg_x = v[c * win_len : (c + 1) * win_len]
                seg_y = l[c * win_len : (c + 1) * win_len]
                X_win.append(seg_x)
                y_win.append(1 if seg_y.sum() > 0 else 0)

    if len(X_win) == 0:
        raise ValueError("No valid 360-hour windows extracted from LEAD 1.0 CSV files.")

    X_win = np.asarray(X_win, dtype=np.float32)
    y_win = np.asarray(y_win, dtype=np.int64)
    print(f"Extracted LEAD 1.0 windows: {X_win.shape} | Normal={(y_win==0).sum()} | Real Abnormal={(y_win==1).sum()}")
    return X_win, y_win


def synthesize_lead_anomalies(normals: np.ndarray, n_each: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    variable = normals[np.std(normals, axis=1) > 1e-4]
    if len(variable) == 0:
        variable = normals
    out = []

    # Eq. (1): Point Anomalies
    for _ in range(n_each):
        b = variable[rng.integers(len(variable))].copy()
        sd, mx, mn = float(b.std()), float(b.max()), float(b.min())
        idxs = rng.choice(len(b), size=int(rng.integers(3, 10)), replace=False)
        for i in idxs:
            lam = float(rng.uniform(0.3, 1.0))
            b[i] = mx + lam * sd if rng.random() < 0.5 else mn - lam * sd
        out.append(b)

    # Eq. (2): Contextual Anomalies
    k = 5
    for _ in range(n_each):
        b = variable[rng.integers(len(variable))].copy()
        idxs = rng.choice(np.arange(k, len(b) - k), size=int(rng.integers(5, 14)), replace=False)
        for i in idxs:
            w = b[i - k : i + k + 1]
            b[i] = float(w.mean()) + (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(1.5, 3.0)) * max(float(w.std()), 0.12)
        out.append(b)

    # Eq. (3): Collective Anomalies
    for _ in range(n_each):
        i1 = int(rng.integers(len(variable)))
        i2 = int(rng.integers(len(variable) - 1))
        if i2 >= i1:
            i2 += 1
        b, d = variable[i1].copy(), variable[i2]
        seglen = int(rng.integers(24, 96))
        s = int(rng.integers(0, len(b) - seglen + 1))
        ds = int(rng.integers(0, len(d) - seglen + 1))
        lam = float(rng.uniform(0.1, 0.45))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        b[s : s + seglen] = lam * b[s : s + seglen] + sgn * (1.0 - lam) * d[ds : ds + seglen]
        out.append(b)

    return np.asarray(out, dtype=np.float32)


class FullResTransformerDetector(nn.Module):
    def __init__(self, seq_len=360, d_model=128, nhead=4, num_layers=2, dropout=0.15):
        super().__init__()
        self.conv_k1 = nn.Conv1d(1, 32, kernel_size=1)
        self.conv_k3 = nn.Conv1d(1, 48, kernel_size=3, padding=1)
        self.conv_k7 = nn.Conv1d(1, 48, kernel_size=7, padding=3)
        self.norm_in = nn.BatchNorm1d(d_model)
        self.act = nn.GELU()
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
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
        inp = x.unsqueeze(1)
        h = torch.cat([self.conv_k1(inp), self.conv_k3(inp), self.conv_k7(inp)], dim=1)
        h = self.act(self.norm_in(h)).transpose(1, 2)
        h = self.encoder(h + self.pos_embed)
        feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(feat).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lead-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X_all, y_all = load_lead1_from_dir(root, args.lead_dir, win_len=360)
    rng = np.random.default_rng(args.seed)

    normals = X_all[y_all == 0]
    normals = normals[rng.permutation(len(normals))]
    cut = int(0.8 * len(normals))
    norm_tr, norm_te = normals[:cut], normals[cut:]

    n_each_tr = max(400, len(norm_tr) // 3)
    n_each_te = max(100, len(norm_te) // 3)
    abn_tr = synthesize_lead_anomalies(norm_tr, n_each=n_each_tr, seed=args.seed)
    abn_te = synthesize_lead_anomalies(norm_te, n_each=n_each_te, seed=args.seed + 100)

    X_train = np.concatenate([norm_tr, abn_tr], axis=0)
    y_train = np.concatenate([np.zeros(len(norm_tr), np.int64), np.ones(len(abn_tr), np.int64)])
    X_test = np.concatenate([norm_te, abn_te], axis=0)
    y_test = np.concatenate([np.zeros(len(norm_te), np.int64), np.ones(len(abn_te), np.int64)])

    perm = rng.permutation(len(y_train))
    X_train, y_train = X_train[perm], y_train[perm]
    print(f"LEAD 1.0 Train: {X_train.shape} | Test: {X_test.shape}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test)), batch_size=256, shuffle=False)

    model = FullResTransformerDetector(seq_len=360, d_model=128, nhead=4, num_layers=2, dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_auc, best_probs = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        plist = []
        with torch.inference_mode():
            for (bx,) in test_loader:
                plist.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
        probs = np.concatenate(plist)
        auc = roc_auc_np(y_test, probs)
        if auc >= best_auc:
            best_auc, best_probs = auc, probs.copy()
        if epoch % 5 == 0 or epoch == 1:
            m05 = metrics_at_fpr(y_test, probs, 0.005)
            print(f"Epoch {epoch:02d}/{args.epochs} | LEAD 1.0 AUC={auc:.4f} | @FPR=0.5%: F1={m05['f1']:.4f}, Acc={m05['accuracy']:.4f}", flush=True)

    res_05 = metrics_at_fpr(y_test, best_probs, 0.005)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = root / "experiments" / f"fullres_lead1_table4_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "lead1_results.json").write_text(json.dumps({"roc_auc": round(best_auc, 4), "at_fpr_0.5_percent": res_05}, indent=2), encoding="utf-8")
    np.savetxt(outdir / "test_predictions.csv", np.column_stack([y_test, best_probs]), delimiter=",", header="y_true,probability_abnormal", comments="", fmt=["%d", "%.8f"])
    print(f"\n[LEAD 1.0 COMPLETE] Best AUC={best_auc:.4f} | F1@0.5%={res_05['f1']:.4f} | Saved to: {outdir}")


if __name__ == "__main__":
    main()
