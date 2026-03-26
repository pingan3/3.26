#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TaskData:
    x: np.ndarray
    y: np.ndarray


class FeatureNormalizer:
    def __init__(self) -> None:
        self.mean = None
        self.std = None

    def fit(self, tasks: Sequence[TaskData]) -> None:
        flat = np.concatenate([t.x.reshape(-1, t.x.shape[-1]) for t in tasks], axis=0)
        self.mean = flat.mean(axis=0, keepdims=True)
        self.std = flat.std(axis=0, keepdims=True) + 1e-8

    def transform_task(self, task: TaskData) -> None:
        task.x = ((task.x - self.mean) / self.std).astype(np.float32)


class LabelNormalizer:
    def __init__(self) -> None:
        self.mean = 0.0
        self.std = 1.0

    def fit(self, values: np.ndarray) -> None:
        self.mean = float(np.mean(values))
        self.std = float(np.std(values) + 1e-8)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


def _as_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def parse_sample(sample) -> np.ndarray:
    if not isinstance(sample, dict):
        raise ValueError("sample should be dict")
    cap = sample.get("path1", sample.get("capacity", sample.get("soh")))
    if cap is None:
        raise ValueError("sample missing path1/capacity")
    cap = _as_numpy(cap).astype(np.float32)
    if cap.ndim == 1:
        cap = cap[:, None]
    elif cap.ndim > 2:
        cap = cap.reshape(cap.shape[0], -1)
    return np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0)


def parse_battery(record) -> TaskData:
    xs = [parse_sample(s) for s in record]
    if len(xs) < 2:
        raise ValueError("not enough windows")
    min_len = min(x.shape[0] for x in xs)
    xs = [x[:min_len] for x in xs]
    x_arr = np.stack(xs).astype(np.float32)
    y_arr = []
    for i, sample in enumerate(record):
        label = sample.get("label", sample.get("next_capacity"))
        if label is None:
            raise ValueError("sample missing label/next_capacity, cannot build supervised capacity target")
        else:
            y_arr.append(float(_as_numpy(label).reshape(-1)[0]))
    y_arr = np.asarray(y_arr, dtype=np.float32)
    return TaskData(x=x_arr, y=y_arr)


def load_tasks(pt_file: str, min_windows: int) -> List[TaskData]:
    try:
        records = torch.load(pt_file, map_location="cpu", weights_only=True)
    except TypeError:
        records = torch.load(pt_file, map_location="cpu")

    if not isinstance(records, list):
        records = [records]

    tasks: List[TaskData] = []
    for rec in records:
        try:
            task = parse_battery(rec)
            if len(task.y) >= min_windows:
                tasks.append(task)
        except Exception:
            continue
    return tasks


def split_train_test_tasks(tasks: Sequence[TaskData], train_ratio: float, seed: int):
    idx = list(range(len(tasks)))
    random.Random(seed).shuffle(idx)
    split = int(len(idx) * train_ratio)
    split = min(max(split, 1), len(idx) - 1)
    return [tasks[i] for i in idx[:split]], [tasks[i] for i in idx[split:]]


class GRURegressor(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(h[-1]).squeeze(-1)


class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.fc(h[-1]).squeeze(-1)


class Chomp1d(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return x[:, :, :-self.size] if self.size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, d=1, dropout=0.1):
        super().__init__()
        pad = (k - 1) * d
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=d), Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=d), Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class TCNRegressor(nn.Module):
    def __init__(self, input_dim, hidden=64, dropout=0.1):
        super().__init__()
        self.tcn = nn.Sequential(
            TemporalBlock(input_dim, hidden // 2, d=1, dropout=dropout),
            TemporalBlock(hidden // 2, hidden, d=2, dropout=dropout),
        )
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        y = self.tcn(x.transpose(1, 2))
        return self.fc(y[:, :, -1]).squeeze(-1)


def build_model(name: str, input_dim: int, hidden=64, layers=2, dropout=0.1):
    n = name.lower()
    if n == "gru":
        return GRURegressor(input_dim, hidden, layers, dropout)
    if n == "lstm":
        return LSTMRegressor(input_dim, hidden, layers, dropout)
    if n == "tcn":
        return TCNRegressor(input_dim, hidden, dropout)
    raise ValueError(name)


def build_dataset(tasks: Sequence[TaskData]) -> Tuple[torch.Tensor, torch.Tensor]:
    xs = np.concatenate([t.x for t in tasks], axis=0)
    ys = np.concatenate([t.y for t in tasks], axis=0)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def train_model(model, train_loader, device, label_norm: LabelNormalizer, epochs=80, lr=1e-3):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        rmse_orig = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            pred_np = pred.detach().cpu().numpy()
            yb_np = yb.detach().cpu().numpy()
            pred_orig = label_norm.inverse(pred_np)
            y_orig = label_norm.inverse(yb_np)
            rmse_orig.append(float(np.sqrt(np.mean((pred_orig - y_orig) ** 2))))
        epoch_loss = float(np.mean(losses)) if losses else float("nan")
        epoch_rmse_orig = float(np.mean(rmse_orig)) if rmse_orig else float("nan")
        print(f"Epoch {ep:03d} | loss(norm)={epoch_loss:.6f} | rmse(orig)={epoch_rmse_orig:.6f}")


def metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - sse / (sst + 1e-12)
    return rmse, mae, r2


def print_data_diagnostics(train_tasks: Sequence[TaskData]) -> None:
    y_train = np.concatenate([t.y for t in train_tasks], axis=0)
    print(
        f"[Diagnostics] Train target (normalized): mean={float(np.mean(y_train)):.6f}, "
        f"std={float(np.std(y_train)):.6f}, min={float(np.min(y_train)):.6f}, max={float(np.max(y_train)):.6f}"
    )

    # 简单基线：用前一时刻标签预测当前标签（持久性假设）
    naive_true, naive_pred = [], []
    for t in train_tasks:
        if len(t.y) > 1:
            naive_true.append(t.y[1:])
            naive_pred.append(t.y[:-1])
    if naive_true:
        naive_true = np.concatenate(naive_true, axis=0)
        naive_pred = np.concatenate(naive_pred, axis=0)
        rmse, mae, r2 = metrics(naive_true, naive_pred)
        print(f"[Diagnostics] Naive(prev-label) on normalized train labels: RMSE={rmse:.6f}, MAE={mae:.6f}, R2={r2:.6f}")


def plot_task(save_path, y_true, y_pred, model_name, task_id, known_steps: int):
    x = np.arange(1, len(y_true) + 1)
    plt.figure(figsize=(8, 4), dpi=140)
    plt.plot(x, y_true, label="Actual Capacity", linewidth=2)
    plt.plot(x, y_pred, label="Predicted Capacity", linewidth=2, linestyle="--")
    plt.axvline(known_steps, linestyle=":", color="gray", label=f"Known prefix ({known_steps})")
    plt.title(f"{model_name.upper()} Task {task_id} Capacity Degradation")
    plt.xlabel("Cycle Number")
    plt.ylabel("Capacity")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def recursive_predict_task(
    model,
    task: TaskData,
    label_norm: LabelNormalizer,
    feat_norm: FeatureNormalizer,
    device: str,
    known_steps: int,
) -> np.ndarray:
    seq_len = task.x.shape[1]
    y_true_norm = task.y.reshape(-1)
    n = len(y_true_norm)

    if known_steps >= n:
        raise ValueError(f"known_steps({known_steps}) 必须 < 测试长度({n})")

    history = list(task.x[0, :, 0].astype(np.float32))  # feature-normalized capacity history
    preds_norm = np.zeros(n, dtype=np.float32)

    with torch.no_grad():
        for t in range(n):
            if t < known_steps:
                y_hat_norm = float(y_true_norm[t])
            else:
                window = np.asarray(history[-seq_len:], dtype=np.float32)
                x_in = torch.tensor(window, dtype=torch.float32, device=device).view(1, seq_len, 1)
                y_hat_norm = float(model(x_in).cpu().item())

            preds_norm[t] = y_hat_norm

            cap_orig = float(label_norm.inverse(np.array([y_hat_norm], dtype=np.float32))[0])
            cap_feat_norm = float((cap_orig - feat_norm.mean[0, 0]) / feat_norm.std[0, 0])
            history.append(cap_feat_norm)

    return preds_norm


def evaluate_model(model, model_name, test_tasks, label_norm, feat_norm, device, result_dir, known_steps: int):
    os.makedirs(result_dir, exist_ok=True)
    model.eval()
    rmse_all, mae_all, r2_all = [], [], []

    with torch.no_grad():
        for i, task in enumerate(test_tasks):
            pred_norm = recursive_predict_task(
                model=model,
                task=task,
                label_norm=label_norm,
                feat_norm=feat_norm,
                device=device,
                known_steps=known_steps,
            )
            true = label_norm.inverse(task.y.reshape(-1))
            pred = label_norm.inverse(pred_norm.reshape(-1))
            rmse, mae, r2 = metrics(true[known_steps:], pred[known_steps:])
            rmse_all.append(rmse)
            mae_all.append(mae)
            r2_all.append(r2)
            plot_task(
                os.path.join(result_dir, f"{model_name}_task_{i:03d}.png"),
                true,
                pred,
                model_name,
                i,
                known_steps=known_steps,
            )
            print(
                f"[{model_name.upper()}] Task {i:03d} (Capacity, after known={known_steps}): "
                f"RMSE={rmse:.6f}, MAE={mae:.6f}, R2={r2:.6f}"
            )

    out = {"RMSE": float(np.mean(rmse_all)), "MAE": float(np.mean(mae_all)), "R2": float(np.mean(r2_all)), "num_tasks": len(rmse_all)}
    with open(os.path.join(result_dir, f"{model_name}_metrics.txt"), "w", encoding="utf-8") as f:
        for k, v in out.items():
            f.write(f"{k}: {v}\n")
    return out


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Non-MAML baselines (GRU/LSTM/TCN) for battery capacity prediction")
    p.add_argument("--data_file", default="processed_TS_data_1.pt")
    p.add_argument("--models", default="gru,lstm,tcn")
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--use_cuda", action="store_true")
    p.add_argument("--min_windows", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--result_dir", default="baseline_capacity_results_400")
    p.add_argument("--known_steps", type=int, default=400, help="测试阶段已知的前几个循环容量")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tasks = load_tasks(args.data_file, min_windows=args.min_windows)
    if len(tasks) < 2:
        raise RuntimeError("need at least 2 valid tasks")

    train_tasks, test_tasks = split_train_test_tasks(tasks, args.train_ratio, args.seed)
    print(f"Split by battery done: train={len(train_tasks)}, test={len(test_tasks)}")

    feat_norm = FeatureNormalizer()
    feat_norm.fit(train_tasks)
    for t in train_tasks:
        feat_norm.transform_task(t)
    for t in test_tasks:
        feat_norm.transform_task(t)

    label_norm = LabelNormalizer()
    label_norm.fit(np.concatenate([t.y for t in train_tasks]))
    for t in train_tasks:
        t.y = label_norm.transform(t.y)
    for t in test_tasks:
        t.y = label_norm.transform(t.y)

    print_data_diagnostics(train_tasks)

    x_train, y_train = build_dataset(train_tasks)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)

    input_dim = x_train.shape[-1]
    all_metrics: Dict[str, Dict[str, float]] = {}

    for model_name in [m.strip().lower() for m in args.models.split(",") if m.strip()]:
        print(f"\n========== Training model: {model_name.upper()} ==========")
        model = build_model(model_name, input_dim, args.hidden_size, args.num_layers, args.dropout)
        print(f"Model params: {sum(p.numel() for p in model.parameters())}")
        train_model(model, train_loader, device, label_norm=label_norm, epochs=args.epochs, lr=args.lr)

        metrics_out = evaluate_model(
            model=model,
            model_name=model_name,
            test_tasks=test_tasks,
            label_norm=label_norm,
            feat_norm=feat_norm,
            device=device,
            result_dir=os.path.join(args.result_dir, model_name),
            known_steps=args.known_steps,
        )
        all_metrics[model_name] = metrics_out
        print(
            f"[{model_name.upper()}] Overall: RMSE={metrics_out['RMSE']:.6f}, "
            f"MAE={metrics_out['MAE']:.6f}, R2={metrics_out['R2']:.6f}, tasks={metrics_out['num_tasks']}"
        )

    avg_rmse = float(np.mean([m["RMSE"] for m in all_metrics.values()]))
    avg_mae = float(np.mean([m["MAE"] for m in all_metrics.values()]))
    avg_r2 = float(np.mean([m["R2"] for m in all_metrics.values()]))
    print(f"\nAVG over models: RMSE={avg_rmse:.6f}, MAE={avg_mae:.6f}, R2={avg_r2:.6f}")

    os.makedirs(args.result_dir, exist_ok=True)
    with open(os.path.join(args.result_dir, "summary_metrics.txt"), "w", encoding="utf-8") as f:
        for name, m in all_metrics.items():
            f.write(f"{name.upper()}: RMSE={m['RMSE']:.6f}, MAE={m['MAE']:.6f}, R2={m['R2']:.6f}, tasks={m['num_tasks']}\n")
        f.write(f"AVG: RMSE={avg_rmse:.6f}, MAE={avg_mae:.6f}, R2={avg_r2:.6f}\n")


if __name__ == "__main__":
    main()
