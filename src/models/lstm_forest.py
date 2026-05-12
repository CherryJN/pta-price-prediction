"""
LSTM-Forest主模型
将随机森林框架与LSTM结合，构建多任务学习模型
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, List, Optional
import copy

from .lstm_unit import LSTMUnit
from .multi_task_head import MultiTaskHead, MultiTaskLoss
from .ensemble import EnsembleAggregator


class LSTMForest(nn.Module):
    """
    LSTM-Forest模型

    核心架构：
    - RF框架：集成N个LSTM模型
    - 随机特征选择：每个LSTM选择K个特征
    - 多任务学习：价格回归 + 方向分类
    - 聚合输出：平均投票
    """

    def __init__(self,
                 input_dim: int,
                 num_models: int = 100,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 feature_subset_size: int = 13,
                 num_classes: int = 3,
                 lambda_price: float = 1.0,
                 lambda_return: float = 1.0,
                 lambda_class: float = 0.5,
                 lambda_derivative: float = 0.0,
                 lambda_direction: float = 0.0,
                 lambda_turning: float = 0.0,
                 magnitude_weight_mode: str = 'none',
                 magnitude_weight_high: float = 1.0,
                 magnitude_weight_threshold_scale: float = 1.0,
                 derivative_mode: str = 'price',
                 target_mode: str = 'return',
                 direction_temperature: float = 0.002,
                 direction_epsilon: float = 0.001,
                 bidirectional: bool = True,
                 feature_indices: Optional[List[int]] = None,
                 device: str = 'cpu'):
        """
        Args:
            input_dim: 输入特征总数
            num_models: LSTM模型数量（论文：100）
            hidden_size: LSTM隐藏层大小
            num_layers: LSTM层数
            dropout: Dropout比例
            feature_subset_size: 每个LSTM选择的特征数
            feature_indices: RF特征选择得到的固定特征索引
            num_classes: 方向分类数（涨/跌/平=3）
            lambda_class: 分类损失权重
            device: 计算设备
        """
        super(LSTMForest, self).__init__()

        self.input_dim = input_dim
        self.num_models = num_models
        self.hidden_size = hidden_size
        self.device = device
        self.rf_feature_indices = None if feature_indices is None else list(feature_indices)

        # 创建N个LSTM单元
        self.lstm_units = nn.ModuleList([
            LSTMUnit(
                input_dim=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                feature_subset_size=feature_subset_size,
                feature_indices=self.rf_feature_indices,
                bidirectional=bidirectional,
            ) for _ in range(num_models)
        ])

        # 每个LSTM单元有一个多任务输出头
        self.task_heads = nn.ModuleList([
            MultiTaskHead(
                input_size=hidden_size,
                hidden_size=hidden_size // 2,
                num_classes=num_classes,
                target_mode=target_mode,
            ) for _ in range(num_models)
        ])

        # 集成聚合器
        self.aggregator = EnsembleAggregator(num_models=num_models)

        # 损失函数
        self.loss_fn = MultiTaskLoss(
            lambda_price=lambda_price,
            lambda_return=lambda_return,
            lambda_class=lambda_class,
            lambda_derivative=lambda_derivative,
            lambda_direction=lambda_direction,
            lambda_turning=lambda_turning,
            magnitude_weight_mode=magnitude_weight_mode,
            magnitude_weight_high=magnitude_weight_high,
            magnitude_weight_threshold_scale=magnitude_weight_threshold_scale,
            derivative_mode=derivative_mode,
            target_mode=target_mode,
            direction_temperature=direction_temperature,
            direction_epsilon=direction_epsilon,
        )

        # 保存每个LSTM选择的特征索引（用于分析）
        self.feature_selections = [unit.feature_indices for unit in self.lstm_units]

    def set_regression_stats(self, regression_mean: float, regression_std: float):
        self.loss_fn.set_regression_stats(regression_mean=regression_mean, regression_std=regression_std)
        for task_head in self.task_heads:
            task_head.set_regression_stats(regression_mean=regression_mean, regression_std=regression_std)

    def _decode_regression_output(self, prediction: torch.Tensor) -> torch.Tensor:
        return self.loss_fn.denormalize_regression_output(prediction)

    def forward(self,
                x: torch.Tensor,
                current_price: torch.Tensor = None,
                return_target: torch.Tensor = None,
                price_target: torch.Tensor = None,
                direction_target: torch.Tensor = None,
                target_price: torch.Tensor = None,
                return_loss: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播

        Args:
            x: 输入序列 (batch, time_steps, features)
            current_price: 当前价格（用于重建预测价格）
            return_target: 收益率真值（可选）
            direction_target: 方向真值（可选）
            return_loss: 是否计算损失

        Returns:
            (收益率预测, 价格预测, 方向预测概率, 信息字典)
        """
        batch_size = x.shape[0]

        return_preds = []
        price_preds = []
        direction_preds = []
        lstm_outputs = []

        for i, (lstm_unit, task_head) in enumerate(zip(self.lstm_units, self.task_heads)):
            lstm_out = lstm_unit(x)
            lstm_outputs.append(lstm_out)

            return_pred, price_pred, direction_pred = task_head(lstm_out, current_price)

            return_preds.append(return_pred)
            price_preds.append(price_pred)
            direction_preds.append(direction_pred)

        # 聚合收益率（用于损失）和方向
        return_final, direction_probs = self.aggregator(return_preds, direction_preds)
        decoded_return_final = self._decode_regression_output(return_final)

        # 价格重建
        if current_price is not None:
            if getattr(self.loss_fn, "target_mode", "return") == "delta":
                price_final = current_price + decoded_return_final.squeeze()
            else:
                price_final = current_price * (1 + decoded_return_final.squeeze())
        else:
            price_final = decoded_return_final

        direction_final = torch.argmax(direction_probs, dim=-1)

        info = {
            'return_preds': return_preds,
            'price_preds': price_preds,
            'direction_preds': direction_preds,
            'lstm_outputs': lstm_outputs,
            'feature_selections': self.feature_selections
        }

        # 计算损失
        if return_loss and return_target is not None and direction_target is not None:
            total_loss = 0
            loss_dict = {
                'price': 0,
                'return': 0,
                'classification': 0,
                'derivative': 0,
                'direction': 0,
                'turning': 0,
                'total': 0,
            }

            for return_pred, price_pred, direction_pred in zip(return_preds, price_preds, direction_preds):
                loss, d = self.loss_fn(
                    return_pred=return_pred,
                    return_target=return_target,
                    price_pred=price_pred,
                    price_target=price_target,
                    direction_pred=direction_pred,
                    direction_target=direction_target,
                    current_price=current_price,
                    target_price=target_price,
                )
                total_loss += loss
                loss_dict['price'] += d['price']
                loss_dict['return'] += d['return']
                loss_dict['classification'] += d['classification']
                loss_dict['derivative'] += d['derivative']
                loss_dict['direction'] += d['direction']
                loss_dict['turning'] += d['turning']

            total_loss = total_loss / self.num_models
            loss_dict['price'] /= self.num_models
            loss_dict['return'] /= self.num_models
            loss_dict['classification'] /= self.num_models
            loss_dict['derivative'] /= self.num_models
            loss_dict['direction'] /= self.num_models
            loss_dict['turning'] /= self.num_models
            loss_dict['total'] = total_loss.item()

            info['loss'] = total_loss
            info['loss_dict'] = loss_dict

        return return_final, price_final, direction_probs, info

    def predict(self, x: torch.Tensor, current_price: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """预测模式"""
        with torch.no_grad():
            return_pred, price_pred, direction_probs, _ = self.forward(x, current_price, return_loss=False)
        return return_pred, price_pred, direction_probs

    def predict_with_uncertainty(self, x: torch.Tensor, current_price: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        带不确定性的预测

        Args:
            x: 输入序列
            current_price: 当前价格（用于重建预测价格）

        Returns:
            {'return_mean', 'return_std', 'price_pred', 'direction_probs'}
        """
        with torch.no_grad():
            batch_size = x.shape[0]

            return_preds = []
            direction_preds = []

            for lstm_unit, task_head in zip(self.lstm_units, self.task_heads):
                lstm_out = lstm_unit(x)
                return_pred, price_pred, direction = task_head(lstm_out, current_price)
                return_preds.append(return_pred)
                direction_preds.append(direction)

            # 收益率均值和标准差
            return_mean, return_std = self.aggregator.get_prediction_uncertainty(return_preds)
            decoded_return_mean = self._decode_regression_output(return_mean)

            # 价格重建
            if current_price is not None:
                if getattr(self.loss_fn, "target_mode", "return") == "delta":
                    price_pred = current_price + decoded_return_mean.squeeze()
                else:
                    price_pred = current_price * (1 + decoded_return_mean.squeeze())
            else:
                price_pred = decoded_return_mean

            # 方向概率
            _, direction_probs = self.aggregator(return_preds, direction_preds)

        return {
            'return_mean': return_mean,
            'return_std': return_std,
            'price_pred': price_pred,
            'direction_probs': direction_probs
        }

    def get_feature_importance(self) -> np.ndarray:
        """
        获取特征重要性（基于各LSTM的特征选择频率）

        Returns:
            特征重要性数组
        """
        feature_counts = np.zeros(self.input_dim)

        for indices in self.feature_selections:
            feature_counts[indices] += 1

        # 归一化
        feature_importance = feature_counts / self.num_models

        return feature_importance

    def get_selected_features_summary(self) -> Dict[int, List[int]]:
        """
        获取每个LSTM选择的特征

        Returns:
            {模型索引: 特征索引列表}
        """
        return {i: indices.tolist() for i, indices in enumerate(self.feature_selections)}


def create_lstm_forest(config: Dict) -> LSTMForest:
    """创建LSTM-Forest模型"""
    model = LSTMForest(
        input_dim=config.get('input_dim', 82),
        num_models=config.get('num_models', 100),
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.2),
        feature_subset_size=config.get('feature_subset_size', 13),
        num_classes=config.get('num_classes', 3),
        lambda_price=config.get('lambda_price', 0.85),
        lambda_return=config.get('lambda_return', 0.85),
        lambda_class=config.get('lambda_class', 0.3),
        lambda_derivative=config.get('lambda_derivative', 0.1),
        lambda_direction=config.get('lambda_direction', 0.0),
        lambda_turning=config.get('lambda_turning', 0.0),
        magnitude_weight_mode=config.get('magnitude_weight_mode', 'none'),
        magnitude_weight_high=config.get('magnitude_weight_high', 1.0),
        magnitude_weight_threshold_scale=config.get('magnitude_weight_threshold_scale', 1.0),
        derivative_mode=config.get('derivative_mode', 'price'),
        target_mode=config.get('target_mode', 'return'),
        direction_temperature=config.get('direction_temperature', 0.002),
        direction_epsilon=config.get('direction_epsilon', 0.001),
        bidirectional=config.get('bidirectional', True),
        feature_indices=config.get('feature_indices'),
        device=config.get('device', 'cpu')
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f'LSTM-Forest模型创建完成')
    print(f'  模型数量: {model.num_models}')
    print(f'  参数总数: {total_params}')

    return model


if __name__ == '__main__':
    # 测试
    config = {
        'input_dim': 82,
        'num_models': 10,  # 测试用10个
        'hidden_size': 64,
        'num_layers': 2,
        'device': 'cpu'
    }

    model = create_lstm_forest(config)

    # 模拟输入
    x = torch.randn(8, 30, 82)  # batch=8, window=30, features=82
    price_target = torch.randn(8)
    direction_target = torch.randint(0, 3, (8,))

    # 前向传播
    price, direction_probs, info = model(x, price_target, direction_target)

    print(f'\n预测结果:')
    print(f'  价格预测: {price.shape}')
    print(f'  方向概率: {direction_probs.shape}')
    print(f'  损失: {info["loss_dict"]}')

    # 特征重要性
    importance = model.get_feature_importance()
    print(f'\n特征重要性（前10）:')
    top_idx = np.argsort(importance)[-10:]
    for idx in top_idx:
        print(f'  特征{idx}: {importance[idx]:.2%}')
