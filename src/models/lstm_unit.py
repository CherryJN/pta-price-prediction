"""
LSTM单元
单个LSTM模型，支持随机特征选择
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional

class LSTMUnit(nn.Module):
    """
    单个LSTM单元

    特点：
    - 随机特征选择：每次训练选择K个随机特征
    - 双向LSTM：捕捉前后时序依赖
    - Dropout：防止过拟合
    """

    def __init__(self,
                 input_dim: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 feature_subset_size: int = 13,
                 feature_indices: Optional[Tuple[int, ...] | list[int] | np.ndarray] = None,
                 bidirectional: bool = True):
        """
        Args:
            input_dim: 输入特征总数
            hidden_size: LSTM隐藏层大小
            num_layers: LSTM层数
            dropout: Dropout比例
            feature_subset_size: 随机选择的特征数量（K）
            feature_indices: 外部特征选择器给出的固定特征索引
            bidirectional: 是否使用双向LSTM
        """
        super(LSTMUnit, self).__init__()

        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        if feature_indices is not None:
            self.feature_indices = np.asarray(feature_indices, dtype=np.int64)
            if self.feature_indices.ndim != 1 or len(self.feature_indices) == 0:
                raise ValueError("feature_indices must be a non-empty 1D sequence")
            if self.feature_indices.min() < 0 or self.feature_indices.max() >= input_dim:
                raise ValueError("feature_indices contains an out-of-range index")
            self.feature_subset_size = len(self.feature_indices)
        else:
            self.feature_subset_size = min(feature_subset_size, input_dim)
            self.feature_indices = np.random.choice(
                input_dim, self.feature_subset_size, replace=False
            )

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=self.feature_subset_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )

        # 输出层
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc = nn.Linear(lstm_output_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入序列 (batch, time_steps, features)

        Returns:
            输出特征 (batch, hidden_size)
        """
        # 随机特征选择
        x_selected = x[:, :, self.feature_indices]

        # LSTM编码
        lstm_out, (h_n, c_n) = self.lstm(x_selected)

        # 取最后一个时间步的输出
        if self.bidirectional:
            # 合并双向输出
            last_output = torch.cat([lstm_out[:, -1, :self.hidden_size],
                                      lstm_out[:, -1, self.hidden_size:]], dim=1)
        else:
            last_output = lstm_out[:, -1, :]

        # 输出层
        out = self.fc(last_output)

        return out

    def get_feature_indices(self) -> np.ndarray:
        """获取当前单元选择的特征索引"""
        return self.feature_indices


class LSTMUnitWithAttention(nn.Module):
    """
    带注意力机制的LSTM单元
    """

    def __init__(self,
                 input_dim: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 feature_subset_size: int = 13):
        super(LSTMUnitWithAttention, self).__init__()

        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.feature_subset_size = min(feature_subset_size, input_dim)

        # 随机特征选择
        self.feature_indices = np.random.choice(
            input_dim, self.feature_subset_size, replace=False
        )

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=self.feature_subset_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # 注意力层
        self.attention = nn.Linear(hidden_size, 1)

        # 输出层
        self.fc = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Returns:
            (输出特征, 注意力权重)
        """
        # 特征选择
        x_selected = x[:, :, self.feature_indices]

        # LSTM编码
        lstm_out, _ = self.lstm(x_selected)  # (batch, time, hidden)

        # 注意力计算
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch, time, 1)

        # 加权求和
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden)

        # 输出层
        out = self.fc(context)

        return out, attn_weights.squeeze(-1)


def create_lstm_unit(config: dict) -> LSTMUnit:
    """创建LSTM单元"""
    return LSTMUnit(
        input_dim=config.get('input_dim', 82),
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.2),
        feature_subset_size=config.get('feature_subset_size', 13)
    )


if __name__ == '__main__':
    # 测试
    config = {'input_dim': 82, 'hidden_size': 64, 'num_layers': 2}
    model = create_lstm_unit(config)

    x = torch.randn(8, 30, 82)  # batch=8, window=30, features=82
    out = model(x)

    print(f'输入: {x.shape}')
    print(f'输出: {out.shape}')
    print(f'选择特征数: {model.feature_subset_size}')
    print(f'特征索引: {model.feature_indices[:5]}...')
