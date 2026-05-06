"""
PTA期货价格预测主程序
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
sys.stdout.reconfigure(encoding='utf-8')

import torch
import pandas as pd
import numpy as np
import yaml
import copy
from datetime import datetime

# 项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.models.lstm_forest import create_lstm_forest
from src.training.trainer import Trainer, prepare_data
from src.training.lag_metrics import evaluate_lag_metrics
from src.training.backtest import build_lstm_forest_predictor, run_walk_forward_backtest
from src.visualization.price_chart import generate_double_bollinger_chart, generate_signals


def main():
    """主函数"""
    print('='*70)
    print('PTA期货价格预测系统 V2')
    print('LSTM-Forest模型 + 双布林带交易信号')
    print('='*70)

    # 加载配置
    config_path = os.path.join(project_root, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 加载处理后的数据
    data_path = os.path.join(project_root, 'data', 'processed', 'full_dataset.csv')
    if not os.path.exists(data_path):
        print('\n错误: 数据文件不存在')
        print('请先运行数据采集脚本:')
        print('  python src/data_collection/fetch_pta_data.py')
        print('  python src/data_collection/fetch_related.py')
        print('  python src/data_collection/fetch_macro.py')
        print('  python src/data_collection/merge_data.py')
        print('  python src/preprocessing/feature_engineering.py')
        return

    df = pd.read_csv(data_path, parse_dates=['date'], index_col='date')
    print(f'\n数据加载: {len(df)}条, {len(df.columns)}列')
    print(f'日期范围: {df.index.min()} ~ {df.index.max()}')

    # 选择特征列（排除日期、符号、市场状态和数据来源标记列）
    exclude_cols = ['date', 'symbol', 'market_states', 'spot_source']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    input_dim = len(feature_cols)

    # 更新配置
    config['model']['input_dim'] = input_dim

    # 准备训练数据
    print('\n[准备训练数据]')
    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df,
        window_size=config['data']['window_size'],
        feature_cols=feature_cols,
        target_col=config['data']['target_col'],
        train_end=config['data']['train_end'],
        val_end=config['data']['val_end']
    )
    config['training']['price_mean'] = scaler_info['price_mean']
    config['training']['price_std'] = scaler_info['price_std']
    config['training']['regression_mean'] = scaler_info['regression_mean']
    config['training']['regression_std'] = scaler_info['regression_std']

    # 创建模型
    print('\n[创建LSTM-Forest模型]')
    model = create_lstm_forest(config['model'])

    # 训练器
    trainer = Trainer(
        model=model,
        config=config['training'],
        device=config['training']['device']
    )

    # 训练模型
    print('\n[开始训练]')
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        early_stop_patience=config['training']['early_stop_patience']
    )

    # 保存模型
    model_path = os.path.join(project_root, config['output']['model_path'])
    trainer.save_model(model_path)

    # 预测测试集
    print('\n[预测测试集]')
    model.eval()
    predictions = []
    actual_prices_list = []

    with torch.no_grad():
        for batch_x, batch_return, batch_price, batch_dir, batch_current, batch_target in test_loader:
            batch_x = batch_x.to(config['training']['device'])
            batch_current = batch_current.to(config['training']['device'])

            # 模型预测
            return_pred, price_pred, direction_probs, _ = model(batch_x, batch_current, return_loss=False)

            # 调试信息
            print(f'  return_pred shape: {return_pred.shape}, values: {return_pred[:3]}')
            print(f'  price_pred shape: {price_pred.shape}, values: {price_pred[:3]}')
            print(f'  batch_current shape: {batch_current.shape}, values: {batch_current[:3]}')

            predictions.extend(price_pred.cpu().numpy().flatten())
            actual_prices_list.extend(batch_target.numpy().flatten())

    # 创建预测数据框（使用正确的目标日期）
    pred_df = pd.DataFrame({
        'date': scaler_info['test_dates'],
        'predicted_price': predictions,
        'actual_price': actual_prices_list[:len(predictions)]
    })

    # 计算误差
    pred_df['error'] = pred_df['predicted_price'] - pred_df['actual_price']
    pred_df['error_pct'] = np.abs(pred_df['error'] / pred_df['actual_price']) * 100  # 误差百分比

    # 方向判断
    pred_df['pred_dir'] = pred_df['predicted_price'].diff().apply(
        lambda x: '上涨' if x > 0 else '下跌' if x < 0 else '持平'
    )
    pred_df['actual_dir'] = pred_df['actual_price'].diff().apply(
        lambda x: '上涨' if x > 0 else '下跌' if x < 0 else '持平'
    )

    # 保存预测结果
    pred_path = os.path.join(project_root, config['output']['prediction_path'], 'predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    print(f'预测结果已保存: {pred_path}')

    # 生成双布林带图表
    print('\n[生成双布林带交易信号图]')

    # 测试区间日期
    test_start = pred_df['date'].iloc[0]
    test_end = pred_df['date'].iloc[-1]

    # 计算测试区间信号（返回带market_states的df）
    signals, df_with_states = generate_signals(df, start_date=str(test_start)[:10])

    predictions_dict = {
        'dates': pred_df['date'].tolist(),
        'prices': pred_df['predicted_price'].tolist(),
        'actuals': pred_df['actual_price'].tolist()
    }

    chart_path = os.path.join(project_root, config['output']['chart_path'])
    # 使用带market_states的df切片
    df_chart = df_with_states.loc[test_start:test_end]
    generate_double_bollinger_chart(
        df=df_chart,
        predictions=predictions_dict,
        signals=signals,
        output_path=chart_path
    )

    # 打印评估结果
    print('\n' + '='*70)
    print('【评估结果】')
    print('='*70)

    mae = np.abs(pred_df['error']).mean()
    rmse = np.sqrt((pred_df['error']**2).mean())
    mape = np.abs(pred_df['error'] / pred_df['actual_price']).mean() * 100
    max_mape = pred_df['error_pct'].max()
    min_mape = pred_df['error_pct'].min()
    # 平均价格
    avg_price = pred_df['actual_price'].mean()
    lag_metrics = evaluate_lag_metrics(
        pred_df['predicted_price'].values,
        pred_df['actual_price'].values
    )
    direction_acc = lag_metrics['direction_accuracy']

    print(f'MAE: {mae:.2f} 元/吨')
    print(f'RMSE: {rmse:.2f} 元/吨')
    print(f'MAPE: {mape:.2f}%')
    print(f'最高MAPE: {max_mape:.2f}%')
    print(f'最低MAPE: {min_mape:.2f}%')
    print(f'MAE/平均价格: {mae/avg_price*100:.2f}%')
    print(f'RMSE/平均价格: {rmse/avg_price*100:.2f}%')
    print(f'方向准确率: {direction_acc:.2%}')
    print(f'测试期平均价格: {avg_price:.2f} 元/吨')

    # 滞后评估（修正版）
    from src.training.lag_metrics import print_lag_metrics_report

    pred_prices_arr = pred_df['predicted_price'].values
    actual_prices_arr = pred_df['actual_price'].values

    print_lag_metrics_report(lag_metrics)

    if config.get('backtest', {}).get('enabled', False):
        print('\n' + '='*70)
        print('【Walk-Forward Backtest】')
        print('='*70)

        backtest_training_config = copy.deepcopy(config['training'])
        backtest_training_config.update(config['backtest'].get('training_overrides', {}))

        predictor = build_lstm_forest_predictor(
            feature_cols=feature_cols,
            data_config=config['data'],
            model_config=config['model'],
            training_config=backtest_training_config,
            validation_size=config['backtest']['validation_size'],
        )
        backtest_result = run_walk_forward_backtest(
            df=df,
            target_col=config['data']['target_col'],
            train_window=config['backtest']['train_window'],
            test_window=config['backtest']['test_window'],
            step_size=config['backtest']['step_size'],
            predictor=predictor,
        )

        summary = backtest_result['summary']
        print(f'窗口数: {summary["num_windows"]}')
        print(f'模型平均MAE: {summary["avg_model_mae"]:.2f}')
        print(f'基线平均MAE: {summary["avg_baseline_mae"]:.2f}')
        print(f'模型平均方向准确率: {summary["avg_model_direction_accuracy"]:.2%}')
        print(f'基线平均方向准确率: {summary["avg_baseline_direction_accuracy"]:.2%}')
        print(f'模型平均最佳相位偏移: {summary["avg_model_best_phase_offset"]:.2f}')
        print(f'基线平均最佳相位偏移: {summary["avg_baseline_best_phase_offset"]:.2f}')

    print('\n【最近10天预测】')
    print(pred_df.tail(10).to_string())

    print('\n' + '='*70)
    print('完成!')
    print('='*70)


if __name__ == '__main__':
    main()
