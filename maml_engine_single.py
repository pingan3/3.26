from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from data_utils_single import TaskData, sample_support_query_indices

# ==========================================
# 内循环 (Inner Loop) / 快速适应 (Fast Adaptation)
# ==========================================
def inner_adapt(
    model: nn.Module,
    fast_weights: OrderedDict,
    x_s: torch.Tensor,
    y_s: torch.Tensor,
    inner_steps: int,
    inner_lr: float,
    second_order: bool,
) -> OrderedDict:
    loss_fn = nn.SmoothL1Loss()
    for _ in range(inner_steps):
        pred = functional_call(model, fast_weights, (x_s,))
        loss = loss_fn(pred, y_s)
        grads = torch.autograd.grad(loss, tuple(fast_weights.values()), create_graph=second_order)
        fast_weights = OrderedDict((n, w - inner_lr * g) for (n, w), g in zip(fast_weights.items(), grads))
    return fast_weights

# ==========================================
# 外循环 (Outer Loop) / 元训练 (Meta-Training)
# ==========================================
def meta_train(
    model: nn.Module,
    train_tasks: List[TaskData],
    device: str,
    support_k: int,
    query_k: int,
    inner_steps: int,
    inner_lr: float,
    meta_lr: float,
    meta_epochs: int,
    meta_batch_size: int,
    second_order: bool,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=meta_lr)
    loss_fn = nn.SmoothL1Loss()
    model.to(device)

    valid_ids = [i for i, t in enumerate(train_tasks) if len(t.y) >= support_k + query_k]
    if not valid_ids:
        raise RuntimeError("No train task has enough windows for support+query")

    train_mode = "MAML(second-order)" if second_order else "FOMAML(first-order)"
    print(f"[MetaTrain] mode={train_mode}, epochs={meta_epochs}, tasks={len(valid_ids)}")

    for epoch in range(1, meta_epochs + 1):
        np.random.shuffle(valid_ids)
        running = []
        for start in range(0, len(valid_ids), meta_batch_size):
            batch_ids = valid_ids[start:start + meta_batch_size]
            meta_loss = 0.0
            used = 0
            for tid in batch_ids:
                task = train_tasks[tid]
                s_idx, q_idx = sample_support_query_indices(len(task.y), support_k, query_k)

                x_s = torch.tensor(task.x[s_idx], dtype=torch.float32, device=device)
                y_s = torch.tensor(task.y[s_idx], dtype=torch.float32, device=device)
                x_q = torch.tensor(task.x[q_idx], dtype=torch.float32, device=device)
                y_q = torch.tensor(task.y[q_idx], dtype=torch.float32, device=device)

                fast_weights = OrderedDict((n, p) for n, p in model.named_parameters())
                fast_weights = inner_adapt(model, fast_weights, x_s, y_s, inner_steps, inner_lr, second_order)
                q_pred = functional_call(model, fast_weights, (x_q,))

                meta_loss = meta_loss + loss_fn(q_pred, y_q)
                used += 1

            if used == 0:
                continue

            meta_loss = meta_loss / used
            optimizer.zero_grad()
            meta_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running.append(float(meta_loss.item()))

        print(f"Epoch {epoch:03d} | meta_loss={np.mean(running):.6f}" if running else f"Epoch {epoch:03d} | no valid batch")




# def _calc_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
#     ss_res = float(np.sum((y_true - y_pred) ** 2))
#     ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
#     if ss_tot <= 1e-12:
#         return float("nan")
#     return 1.0 - ss_res / ss_tot


def plot_capacity_curve(
    save_path: str,
    full_true: np.ndarray,
    support_idx: np.ndarray,
    query_idx: np.ndarray,
    pred_query: np.ndarray,
    title: str,
) -> None:
    full_pred = np.full_like(full_true, np.nan, dtype=np.float32)
    full_pred[support_idx] = full_true[support_idx]
    full_pred[query_idx] = pred_query

    plt.figure(figsize=(9, 4))
    x = np.arange(len(full_true))
    plt.plot(x, full_true, label="Actual Capacity", linewidth=2)
    plt.plot(x, full_pred, label="Predicted Capacity", linewidth=2)
    plt.axvline(support_idx[-1], linestyle="--", color="gray", alpha=0.8, label="Support/Query split")
    plt.title(title)
    plt.xlabel("Window Index")
    plt.ylabel("Capacity")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()

def evaluate(
    model: nn.Module,
    test_tasks: List[TaskData],
    normalizer,
    device: str,
    support_k: int,
    eval_inner_steps: int,
    inner_lr: float,
    max_test_tasks: int,
    result_dir: str,
) -> Dict[str, float]:
    import os
    os.makedirs(result_dir, exist_ok=True)

    model.to(device)
    model.eval()

    rmse_all, mae_all, r2_all = [], [], []
    tasks_used = 0

    for i, task in enumerate(test_tasks):
        if tasks_used >= max_test_tasks:
            break
        n = len(task.y)
        if n <= support_k + 1:
            continue

        s_idx = np.arange(support_k)
        q_idx = np.arange(support_k, n)

        x_s = torch.tensor(task.x[s_idx], dtype=torch.float32, device=device)
        y_s = torch.tensor(task.y[s_idx], dtype=torch.float32, device=device)
        x_q = torch.tensor(task.x[q_idx], dtype=torch.float32, device=device)

        was_training = model.training
        model.train()
        fast_weights = OrderedDict((n, p) for n, p in model.named_parameters())
        fast_weights = inner_adapt(model, fast_weights, x_s, y_s, eval_inner_steps, inner_lr, second_order=False)
        model.train(was_training)

        with torch.no_grad():
            pred_norm = functional_call(model, fast_weights, (x_q,)).cpu().numpy()

        pred = normalizer.inverse(pred_norm.reshape(-1)) * task.cap_scale
        true = normalizer.inverse(task.y[q_idx].reshape(-1)) * task.cap_scale

        # 2. 使用 sklearn 库函数计算三大核心指标
        # MAE: 平均绝对误差，反应预测值偏离真实值的平均程度
        mae = mean_absolute_error(true, pred)
        
        # RMSE: 均方根误差，对离群点（预测偏差大的点）更敏感
        # 注意：mse 函数通过 squared=False 直接返回 rmse (较新版本 sklearn)
        # 或者直接用 np.sqrt(mean_squared_error(true, pred)) 最稳妥
        rmse = np.sqrt(mean_squared_error(true, pred))
        
        # R2: 决定系数，越接近 1 表示模型拟合效果越好
        r2 = r2_score(true, pred)

        rmse_all.append(rmse)
        mae_all.append(mae)
        r2_all.append(r2)

        full_true = normalizer.inverse(task.y.reshape(-1)) * task.cap_scale
        plot_capacity_curve(
            save_path=os.path.join(result_dir, f"test_task_{i:03d}_capacity_curve.png"),
            full_true=full_true,
            support_idx=s_idx,
            query_idx=q_idx,
            pred_query=pred,
            title=f"Test Task {i} Capacity Degradation",
        )

        tasks_used += 1
        print(f"Test task {i:03d}: RMSE={rmse:.6f}, MAE={mae:.6f}, R2={r2:.6f}")

    if tasks_used == 0:
        raise RuntimeError("No test task was evaluated")

    metrics = {
        "RMSE": float(np.mean(rmse_all)),
        "MAE": float(np.mean(mae_all)),
        "R2": float(np.nanmean(r2_all)),
        "num_tasks": tasks_used,
    }

    with open(os.path.join(result_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join([f"{k}: {v}" for k, v in metrics.items()]))

    return metrics