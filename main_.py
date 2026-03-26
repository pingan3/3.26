#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-GRU + MAML training script.

Use one .pt file and split tasks by battery index:
- 80% for meta-train
- 20% for meta-test
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from data_utils_single import (
    FeatureNormalizer,
    LabelNormalizer,
    load_tasks,
    split_train_test_tasks,
)
from maml_engine_single import evaluate, meta_train
from model_single_gru import SingleGRURegressor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GRU MAML for capacity prediction")
    parser.add_argument("--data_file", default="processed_NCM_data_2.pt", help="single .pt file")#processed_NCM_NCA_data_1.pt
    parser.add_argument("--train_ratio", type=float, default=0.2, help="train split ratio")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--use_cuda", action="store_true")

    parser.add_argument("--min_windows", type=int, default=20)
    parser.add_argument("--support_k", type=int, default=5)
    parser.add_argument("--query_k", type=int, default=10)
    parser.add_argument("--inner_steps", type=int, default=3)
    parser.add_argument("--eval_inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=1e-3)
    parser.add_argument("--meta_lr", type=float, default=1e-3)
    parser.add_argument("--meta_epochs", type=int, default=35)
    parser.add_argument("--meta_batch_size", type=int, default=4)
    parser.add_argument("--second_order", action="store_true", help="enable full second-order MAML")

    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_test_tasks", type=int, default=20)
    parser.add_argument("--result_dir", default="maml_results_single_NCM_5_10_s0.2_2", help="save metrics/plots directory")
    return parser.parse_args()


def main() -> None:
    args = build_args()
    set_seed(args.seed)
    device = "cuda" if args.use_cuda and torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    all_tasks = load_tasks(args.data_file, min_windows=max(args.min_windows, args.support_k + 1))
    if not all_tasks:
        raise RuntimeError("No valid task loaded from data_file")

    train_tasks, test_tasks = split_train_test_tasks(all_tasks, args.train_ratio, args.seed)
    print(f"Split done: train={len(train_tasks)}, test={len(test_tasks)}")

    feat_norm = FeatureNormalizer()
    feat_norm.fit(train_tasks)
    for t in train_tasks:
        feat_norm.transform_task(t)
    for t in test_tasks:
        feat_norm.transform_task(t)

    label_norm = LabelNormalizer()
    label_norm.fit(np.concatenate([t.y for t in train_tasks], axis=0))
    for t in train_tasks:
        t.y = label_norm.transform(t.y)
    for t in test_tasks:
        t.y = label_norm.transform(t.y)

    input_dim = train_tasks[0].x.shape[-1]
    model = SingleGRURegressor(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    print(f"Model params: {sum(p.numel() for p in model.parameters())}")

    meta_train(
        model=model,
        train_tasks=train_tasks,
        device=device,
        support_k=args.support_k,
        query_k=args.query_k,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        meta_epochs=args.meta_epochs,
        meta_batch_size=args.meta_batch_size,
        second_order=args.second_order,
    )

    metrics = evaluate(
        model=model,
        test_tasks=test_tasks,
        normalizer=label_norm,
        device=device,
        support_k=args.support_k,
        eval_inner_steps=args.eval_inner_steps,
        inner_lr=args.inner_lr,
        max_test_tasks=args.max_test_tasks,
        result_dir=args.result_dir,
    )
    print(f"Overall metrics: RMSE={metrics['RMSE']:.6f}, MAE={metrics['MAE']:.6f}, R2={metrics['R2']:.6f}, tasks={metrics['num_tasks']}")


if __name__ == "__main__":
    main()