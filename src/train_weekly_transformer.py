#!/usr/bin/env python3
"""
Repaired SGCC Reproduction & Real-Validation Script (Zero external deps beyond numpy & torch).
"""

from __future__ import annotations
import argparse, json, random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split_indices(y: np.ndarray, test_ratio: float = 0.20, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls).copy()
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * test_ratio)))
        val_idx.append(cls_idx[:n_val])
        train_idx.append(cls_idx[n_val:])
    tr = np.concatenate(train_idx)
    va = np.concatenate(val_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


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


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    desc = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[desc]
    tps = np.cumsum(y_true)
    fps = np.cumsum(1 - y_true)
    prec = tps / np.maximum(1, tps + fps)
    rec = tps / max(1, y_true.sum())
    rec_diff = np.diff(np.r_[0.0, rec])
    return float(np.sum(prec * rec_diff))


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
        "actual_fpr": float(fp / max(1, fp + tn)),
        "recall": float(rec),
        "precision": float(prec),
        "f1": float(f1),
        "accuracy": float(acc),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def generate_clean_synthetic(x_opt: np.ndarray, y_opt: np.ndarray, n_each: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    normals = x_opt[y_opt == 0]
    active_mask = (normals > 1e-6).sum(axis=1) >= 45
    active_normals = normals[active_mask] if active_mask.any() else normals

    samples = []
    # 1) Point anomalies (clipped to [0, 1.5])
    for _ in range(n_each):
        base = active_normals[rng.integers(len(active_normals))].copy()
        act_idx = np.flatnonzero(base > 1e-6)
        if len(act_idx) == 0:
            act_idx = np.arange(len(base))
        n_spikes = int(rng.integers(2, 7))
        chosen = rng.choice(act_idx, size=min(n_spikes, len(act_idx)), replace=False)
        sigma = float(np.std(base[act_idx]))
        lam = float(rng.uniform(0.3, 1.0))
        if rng.random() < 0.7:
            base[chosen] = np.clip(np.max(base) + lam * sigma, 0.0, 1.5)
        else:
            base[chosen] = np.clip(np.min(base[act_idx]) - lam * sigma, 0.0, 1.0)
        samples.append(base)

    # 2) Contextual anomalies (window k=5, clipped to [0, 1.5])
    k = 5
    for _ in range(n_each):
        base = active_normals[rng.integers(len(active_normals))].copy()
        idx = int(rng.integers(k, len(base) - k))
        win = base[idx - k : idx + k + 1]
        mu, sigma = float(win.mean()), float(win.std())
        lam = float(rng.uniform(0.4, 1.2))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        base[idx] = float(np.clip(mu + sign * lam * max(sigma, 0.05), 0.0, 1.5))
        samples.append(base)

    # 3) Collective anomalies (14..60 day windows, clipped >= 0)
    for _ in range(n_each):
        i1 = int(rng.integers(len(active_normals)))
        i2 = int(rng.integers(len(active_normals) - 1))
        if i2 >= i1:
            i2 += 1
        base = active_normals[i1].copy()
        donor = active_normals[i2]
        seglen = int(rng.integers(14, 61))
        start = int(rng.integers(0, len(base) - seglen + 1))
        d_start = int(rng.integers(0, len(donor) - seglen + 1))
        lam = float(rng.uniform(0.1, 0.6))
        if rng.random() < 0.65:
            base[start : start + seglen] = np.clip(
                lam * base[start : start + seglen] - (1.0 - lam) * donor[d_start : d_start + seglen],
                0.0,
                1.5,
            )
        else:
            base[start : start + seglen] = np.clip(
                lam * base[start : start + seglen] + (1.0 - lam) * donor[d_start : d_start + seglen],
                0.0,
                1.5,
            )
        samples.append(base)

    return np.asarray(samples, dtype=np.float32)


class WeeklyPositionalTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=2, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, d_model, kernel_size=7, stride=7),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 52, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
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
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        mask = (x > 1e-6).float()
        inp = torch.stack([x, mask], dim=1)
        h = self.stem(inp).transpose(1, 2)
        h = self.encoder(h + self.pos_embed)
        feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(feat).squeeze(-1)


def train_and_eval(x_fit, y_fit, sample_w, x_val, y_val, x_test, args, device):
    set_seed(args.seed)
    model = WeeklyPositionalTransformer(d_model=128, nhead=4, num_layers=2, dropout=0.25).to(device)

    pos_mass = float(sample_w[y_fit == 1].sum())
    neg_mass = float(sample_w[y_fit == 0].sum())
    pos_weight = torch.tensor([min(6.0, max(1.0, neg_mass / max(1.0, pos_mass)))], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    train_ds = TensorDataset(
        torch.from_numpy(x_fit),
        torch.from_numpy(y_fit.astype(np.float32)),
        torch.from_numpy(sample_w.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32))),
        batch_size=args.batch_size * 2,
        shuffle=False,
    )

    best_auc = -1.0
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum, tr_w_sum = 0.0, 0.0
        for bx, by, bw in train_loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            per_loss = nn.functional.binary_cross_entropy_with_logits(
                logits, by, pos_weight=pos_weight, reduction="none"
            )
            w_sum = bw.sum().clamp_min(1e-8)
            loss = (per_loss * bw).sum() / w_sum
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float((per_loss.detach() * bw).sum().item())
            tr_w_sum += float(w_sum.item())
        scheduler.step()

        model.eval()
        v_probs, v_true = [], []
        with torch.inference_mode():
            for bx, by in val_loader:
                bx = bx.to(device)
                v_probs.append(torch.sigmoid(model(bx)).cpu().numpy())
                v_true.append(by.numpy())
        yv = np.concatenate(v_true)
        pv = np.concatenate(v_probs)
        val_auc = roc_auc_np(yv, pv)

        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} | train_loss={tr_loss_sum/tr_w_sum:.5f} | "
            f"real_val_AUC={val_auc:.5f} | best_epoch={best_epoch:03d}",
            flush=True,
        )
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch} (best_val_AUC={best_auc:.5f}).")
            break

    model.load_state_dict(best_state)
    model.eval()
    test_loader = DataLoader(TensorDataset(torch.from_numpy(x_test)), batch_size=256, shuffle=False)
    preds = []
    with torch.inference_mode():
        for (bx,) in test_loader:
            preds.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
    return np.concatenate(preds), best_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-npz", default="data/SGCC_ZHENG_REAL_SPLIT_80_20.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--n-each", type=int, default=4000)
    parser.add_argument("--synthetic-weight", type=float, default=0.35)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    npz_path = Path(args.train_npz) if Path(args.train_npz).is_absolute() else root / args.train_npz
    if not npz_path.exists():
        alt = root / "data" / "SGCC_SPLIT_REAL_80_20.npz"
        if alt.exists():
            npz_path = alt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    with np.load(npz_path, allow_pickle=True) as d:
        x_train = np.asarray(d["X_train_real"], dtype=np.float32)
        y_train = np.asarray(d["y_train_real"], dtype=np.int64)
        x_test = np.asarray(d["X_test"], dtype=np.float32)
        y_test = np.asarray(d["y_test"], dtype=np.int64)

    opt_idx, val_idx = stratified_split_indices(y_train, test_ratio=0.20, seed=args.seed)
    x_opt, y_opt = x_train[opt_idx], y_train[opt_idx]
    x_val, y_val = x_train[val_idx], y_train[val_idx]

    print("\n--- Condition 1: WITHOUT Synthetic Anomalies ---")
    w_real = np.ones(len(y_opt), dtype=np.float32)
    prob_wo, _ = train_and_eval(x_opt, y_opt, w_real, x_val, y_val, x_test, args, device)

    print("\n--- Condition 2: WITH Repaired Synthetic Anomalies ---")
    synth = generate_clean_synthetic(x_opt, y_opt, n_each=args.n_each, seed=args.seed)
    x_aug = np.concatenate([x_opt, synth], axis=0)
    y_aug = np.concatenate([y_opt, np.ones(len(synth), dtype=np.int64)])
    w_aug = np.concatenate([
        np.ones(len(y_opt), dtype=np.float32),
        np.full(len(synth), args.synthetic_weight, dtype=np.float32),
    ])
    prob_w, _ = train_and_eval(x_aug, y_aug, w_aug, x_val, y_val, x_test, args, device)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = root / "experiments" / f"repaired_weekly_transformer_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, p in [("without_synth", prob_wo), ("with_synth_repaired", prob_w)]:
        res = {
            "condition": name,
            "roc_auc": roc_auc_np(y_test, p),
            "average_precision": average_precision_np(y_test, p),
            "at_fpr_0.5_percent": metrics_at_fpr(y_test, p, 0.005),
            "at_fpr_5_percent": metrics_at_fpr(y_test, p, 0.05),
        }
        summary.append(res)
        np.savetxt(
            outdir / f"{name}_test_predictions.csv",
            np.column_stack([y_test, p]),
            delimiter=",",
            header="y_true,probability_abnormal",
            comments="",
            fmt=["%d", "%.8f"],
        )

    (outdir / "repaired_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n========== FINAL COMPARISON (UNTOUCHED REAL TEST) ==========")
    print(json.dumps(summary, indent=2))
    print("Saved to:", outdir)


if __name__ == "__main__":
    main()