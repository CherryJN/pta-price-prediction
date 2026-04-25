"""
集成聚合模块
聚合多个LSTM单元的预测结果
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Dict

class EnsembleAggregator(nn.Module):
    """
    集成聚合器

    聚合策略：
    - 回归：平均投票
    - 分类：软投票（平均概率）
    """

    def __init__(self,
                 num_models: int = 100,
                 aggregation_method: str = 'mean'):
        """
        Args:
            num_models: LSTM模型数量
            aggregation_method: 聚合方法 ('mean', 'weighted')
        """
        super(EnsembleAggregator, self).__init__()

        self.num_models = num_models
        self.aggregation_method = aggregation_method

        # 如果使用加权聚合，可以存储各模型权重
        if aggregation_method == 'weighted':
            self.model_weights = nn.Parameter(
                torch.ones(num_models) / num_models
            )

    def forward(self,
                price_preds: List[torch.Tensor],
                direction_preds: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        聚合多个模型的预测

        Args:
            price_preds: 各模型价格预测列表 [(batch, 1), ...]
            direction_preds: 各模型方向预测列表 [(batch, num_classes), ...]

        Returns:
            (聚合价格预测, 聚合方向预测)
        """
        # 价格聚合：平均
        price_stack = torch.stack(price_preds, dim=0)  # (num_models, batch, 1)

        if self.aggregation_method == 'mean':
            price_final = price_stack.mean(dim=0)  # (batch, 1)
        elif self.aggregation_method == 'weighted':
            weights = torch.softmax(self.model_weights, dim=0)
            price_final = (price_stack * weights.unsqueeze(1).unsqueeze(2)).sum(dim=0)
        else:
            price_final = price_stack.mean(dim=0)

        # 方向聚合：软投票（平均概率）
        direction_stack = torch.stack(direction_preds, dim=0)  # (num_models, batch, num_classes)

        # 先转换为概率
        probs_stack = torch.softmax(direction_stack, dim=-1)  # (num_models, batch, num_classes)

        # 平均概率
        probs_mean = probs_stack.mean(dim=0)  # (batch, num_classes)

        # 取最大概率的类别
        direction_final = torch.argmax(probs_mean, dim=-1)  # (batch)

        # 也返回概率用于分析
        direction_probs = probs_mean

        return price_final, direction_probs

    def get_prediction_uncertainty(self,
                                   price_preds: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算预测不确定性（基于各模型预测方差）

        Returns:
            (预测均值, 预测标准差)
        """
        price_stack = torch.stack(price_preds, dim=0)

        mean = price_stack.mean(dim=0)
        std = price_stack.std(dim=0)

        return mean, std


def aggregate_predictions(predictions: Dict[str, List],
                          method: str = 'mean') -> Dict[str, np.ndarray]:
    """
    聚合预测结果（numpy版本，用于后处理）

    Args:
        predictions: {'price': [...], 'direction': [...]}
        method: 聚合方法

    Returns:
        {'price': ndarray, 'direction': ndarray, 'direction_probs': ndarray}
    """
    # 价格聚合
    prices = np.array(predictions['price'])  # (num_models, batch)
    if method == 'mean':
        price_final = prices.mean(axis=0)
        price_std = prices.std(axis=0)
    else:
        price_final = prices.mean(axis=0)
        price_std = prices.std(axis=0)

    # 方向聚合
    directions = np.array(predictions['direction'])  # (num_models, batch, num_classes)

    # 软投票：平均概率
    probs_mean = directions.mean(axis=0)  # (batch, num_classes)
    direction_final = np.argmax(probs_mean, axis=-1)  # (batch)

    return {
        'price': price_final,
        'price_std': price_std,
        'direction': direction_final,
        'direction_probs': probs_mean
    }


if __name__ == '__main__':
    # 测试
    aggregator = EnsembleAggregator(num_models=10)

    # 模拟10个模型的预测
    price_preds = [torch.randn(8, 1) for _ in range(10)]
    direction_preds = [torch.randn(8, 3) for _ in range(10)]

    price_final, direction_probs = aggregator(price_preds, direction_preds)

    print(f'聚合价格: {price_final.shape}')
    print(f'方向概率: {direction_probs.shape}')

    # 测试不确定性
    mean, std = aggregator.get_prediction_uncertainty(price_preds)
    print(f'价格均值: {mean.shape}')
    print(f'价格标准差: {std.shape}')