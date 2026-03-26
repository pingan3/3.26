from __future__ import annotations

import torch
import torch.nn as nn


class SingleGRURegressor(nn.Module):
    """Single-path GRU regressor for capacity prediction."""
    """
    单路径 GRU 回归器，用于预测容量（Capacity prediction）。
    继承自 PyTorch 的 nn.Module，是构建所有神经网络模型的基类。
    """

    def __init__(
        self,
        input_dim: int,        # 输入特征的维度（即每个时间步有多少个特征）
        hidden_size: int = 64, # GRU 隐藏层的维度（神经元个数），默认 64
        num_layers: int = 2,   # GRU 的层数，默认 2 层
        dropout: float = 0.1,  # Dropout 概率，用于防止过拟合，默认 0.1
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # 定义回归头（Regression Head）：一个多层感知机（MLP），用于将 GRU 提取的高维特征映射为单一的预测值
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),# 第一层线性全连接层：保持隐藏层维度不变 (hidden_size -> hidden_size)
            nn.ReLU(),                          # 激活函数：引入非线性，使网络能够学习复杂的映射关系
            nn.Linear(hidden_size, 1),          # 第二层线性全连接层：将特征压缩到 1 维 (hidden_size -> 1)，输出最终的预测数值
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # 将输入序列传入 GRU 层。
        # GRU 返回两个值：
        # 1. out: 所有时间步的输出特征 (batch_size, seq_length, hidden_size)，这里用 `_` 占位符忽略它
        # 2. h: 最后一个时间步的隐藏状态，形状为 (num_layers, batch_size, hidden_size)
        _, h = self.gru(x_seq)
        # h[-1] 取出 GRU 最后一层（最顶层）在最后一个时间步的隐藏状态，形状变为 (batch_size, hidden_size)。
        # 这通常被认为浓缩了整个输入序列的全局时间特征。
        # 然后将其传入回归头 self.head 进行预测，输出形状为 (batch_size, 1)。
        # 最后，使用 .squeeze(-1) 去除最后一个维度（大小为1的维度），使其变成一维张量 (batch_size,)，方便后续与一维的标签 y 计算损失。
        return self.head(h[-1]).squeeze(-1)