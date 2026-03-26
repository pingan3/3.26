from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch


# 使用 dataclass 定义一个数据类，用于存储单个任务（例如单个电池的完整生命周期）的数据
@dataclass
class TaskData:
    x: np.ndarray  # (num_windows, seq, feat_dim)
    y: np.ndarray  # (num_windows,)
    cap_scale: float = 1.0  # 容量缩放比例

# 特征归一化类（Z-score 标准化）
class FeatureNormalizer:
    def __init__(self) -> None:
        # 初始化均值和标准差
        self.mean = 0.0
        self.std = 1.0

    def fit(self, tasks: Sequence[TaskData]) -> None:
        # 遍历所有任务，将特征 x 的前两个维度（窗口数和序列长）展平，把所有样本拼接在一起
        flat = np.concatenate([t.x.reshape(-1, t.x.shape[-1]) for t in tasks], axis=0)
        self.mean = flat.mean(axis=0, keepdims=True)
        self.std = flat.std(axis=0, keepdims=True) + 1e-8

    def transform_task(self, task: TaskData) -> None:
        # 对传入的 TaskData 对象的特征 x 进行标准化操作 (x - mean) / std，并转换回 float32 类型
        task.x = ((task.x - self.mean) / self.std).astype(np.float32)

# 标签归一化类（Z-score 标准化）
class LabelNormalizer:
    def __init__(self) -> None:
        self.mean = 0.0
        self.std = 1.0

    def fit(self, values: np.ndarray) -> None:
        self.mean = float(np.mean(values))
        self.std = float(np.std(values) + 1e-8)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean

# 辅助函数：将 PyTorch 张量或其他数据类型转换为 NumPy 数组
def _as_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

# 解析单个样本（通常包含单个时间窗的特征和对应的标签）
def parse_sample(sample) -> Tuple[np.ndarray, float]:
    cap = None
    label = None

    if isinstance(sample, dict):
        cap = sample.get("path1", sample.get("soh", sample.get("capacity")))
        label = sample.get("label", sample.get("next_capacity", sample.get("rul")))
    elif isinstance(sample, (tuple, list)):
        if len(sample) >= 1:
            cap = sample[0]
        if len(sample) >= 3:
            label = sample[2]

    if cap is None:
        raise ValueError("sample missing path1/capacity")

    cap = _as_numpy(cap).astype(np.float32)
    cap = np.nan_to_num(cap, nan=0.0, posinf=0.0, neginf=0.0)

    if cap.ndim == 1:
        cap = cap[:, None]
    elif cap.ndim > 2:
        cap = cap.reshape(cap.shape[0], -1)

    if label is None:
        label = float(cap[-1, 0])
    else:
        label = float(np.asarray(_as_numpy(label)).reshape(-1)[0])

    return cap, label

# 解析一条完整的电池记录（包含多个连续时间窗的样本）
def parse_battery(record) -> TaskData:
    if not isinstance(record, (list, tuple)):
        raise ValueError("battery record should be list/tuple")

    xs, ys = [], []
    for sample in record:
        x, y = parse_sample(sample)
        xs.append(x)
        ys.append(y)

    if len(xs) < 2:
        raise ValueError("not enough windows in one battery")

    min_len = min(x.shape[0] for x in xs)
    xs = [x[:min_len] for x in xs]

    x_arr = np.stack(xs).astype(np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)

    cap_scale = float(np.nanmedian(x_arr[:, -1, 0])) if x_arr.ndim == 3 else float(np.nanmedian(x_arr))
    if (not np.isfinite(cap_scale)) or abs(cap_scale) < 1e-8:
        cap_scale = 1.0

    x_arr = x_arr / cap_scale
    y_arr = y_arr / cap_scale

    return TaskData(x=x_arr, y=y_arr, cap_scale=cap_scale)


# 从 .pt 文件加载任务数据列表
def load_tasks(pt_file: str, min_windows: int) -> List[TaskData]:
    if not os.path.exists(pt_file):
        raise FileNotFoundError(f"file not found: {pt_file}")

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

# 按照给定比例和随机种子，划分训练任务和测试任务（按电池划分）
def split_train_test_tasks(tasks: Sequence[TaskData], train_ratio: float, seed: int) -> Tuple[List[TaskData], List[TaskData]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    if len(tasks) < 2:
        raise RuntimeError("need at least 2 tasks to split")

    idx = list(range(len(tasks)))
    rng = random.Random(seed)
    rng.shuffle(idx)

    split = int(len(idx) * train_ratio)
    split = min(max(split, 1), len(idx) - 1)

    train_idx = idx[:split]
    test_idx = idx[split:]
    return [tasks[i] for i in train_idx], [tasks[i] for i in test_idx]

# 为元学习（Meta-Learning）采样支持集（Support Set）和查询集（Query Set）的索引
def sample_support_query_indices(n: int, support_k: int, query_k: int) -> Tuple[np.ndarray, np.ndarray]:
    if n < support_k + query_k:
        raise ValueError("task length shorter than support_k + query_k")
    max_start = n - (support_k + query_k)
    start = np.random.randint(0, max_start + 1) if max_start > 0 else 0
    support_idx = np.arange(start, start + support_k)
    query_idx = np.arange(start + support_k, start + support_k + query_k)
    return support_idx, query_idx