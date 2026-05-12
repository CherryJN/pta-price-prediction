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
from src.preprocessing.rf_feature_selection import build_next_day_target, select_rf_features
from src.visualization.price_chart import (
    generate_double_bollinger_chart,
    generate_signals,
    prepare_chart_signals,
)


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

    rf_config = config.get('feature_selection', {}).get('rf', {})

    # 选择特征列（排除日期、符号、市场状态和数据来源标记列）
    exclude_cols = ['date', 'symbol', 'market_states', 'spot_source']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    input_dim = len(feature_cols)

    # 更新配置
    config['model']['input_dim'] = input_dim

    selected_feature_cols = feature_cols
    if rf_config.get('enabled', False):
        print('\n[RF特征选择]')
        train_end_date = pd.to_datetime(config['data']['train_end'])
        train_df_for_rf = df.loc[:train_end_date].copy()
        rf_target = build_next_day_target(
            train_df_for_rf[config['data']['target_col']],
            target_type=rf_config.get('target_type', 'return'),
            direction_epsilon=config['model'].get('direction_epsilon', 0.001),
        )
        rf_result = select_rf_features(
            df=train_df_for_rf,
            feature_cols=feature_cols,
            target=rf_target,
            max_features=rf_config.get('max_features', config['model'].get('feature_subset_size', 25)),
            min_features=rf_config.get('min_features', 20),
            n_estimators=rf_config.get('n_estimators', 200),
            random_state=rf_config.get('random_state', 42),
            max_depth=rf_config.get('max_depth'),
            cv_splits=rf_config.get('cv_splits', 3),
            target_type=rf_config.get('target_type', 'return'),
        )
        selected_feature_cols = rf_result.selected_features
        config['model']['feature_indices'] = list(range(len(selected_feature_cols)))
        config['model']['feature_subset_size'] = len(selected_feature_cols)
        config['model']['rf_feature_selection'] = dict(rf_config)
        print(f'  RF选择特征数: {len(selected_feature_cols)} / {len(feature_cols)}')
        print('  重要性Top10:')
        for _, row in rf_result.importance_frame.head(10).iterrows():
            print(f"    {row['feature']}: {row['importance']:.4f}")

    # 准备训练数据
    print('\n[准备训练数据]')
    train_loader, val_loader, test_loader, scaler_info = prepare_data(
        df,
        window_size=config['data']['window_size'],
        feature_cols=selected_feature_cols,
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

    # 预测测试集 + 预测未来一天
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

            predictions.extend(price_pred.cpu().numpy().flatten())
            actual_prices_list.extend(batch_target.numpy().flatten())

    # 创建预测数据框（使用正确的目标日期）
    pred_df = pd.DataFrame({
        'date': scaler_info['test_dates'],
        'predicted_price': predictions,
        'actual_price': actual_prices_list[:len(predictions)]
    })

    # ========== 预测未来一天（超出已有数据的下一个交易日）==========
    print('\n[预测未来一天]')
    # 获取训练时的标准化参数
    train_end_date = pd.to_datetime(config['data']['train_end'])
    train_df = df[:train_end_date]
    train_prices = train_df[config['data']['target_col']].values
    price_mean = train_prices.mean()
    price_std = train_prices.std()

    # 价格类列
    price_cols = [c for c in selected_feature_cols if any(token in c.lower() for token in ['avg', 'open', 'high', 'low', 'close', 'settle'])]

    # 其他列的标准化参数
    col_stats = {}
    for col in selected_feature_cols:
        col_data = train_df[col].values.astype(np.float32)
        col_stats[col] = {'mean': col_data.mean(), 'std': col_data.std() if col_data.std() > 0 else 1.0}

    # 取最后30天数据作为输入窗口
    window_size = config['data']['window_size']
    window_data = df.iloc[-window_size:][selected_feature_cols].values.astype(np.float32)
    current_price = df.iloc[-1][config['data']['target_col']]

    # 标准化
    normalized_window = np.zeros_like(window_data)
    for idx, col in enumerate(selected_feature_cols):
        if col in price_cols:
            normalized_window[:, idx] = (window_data[:, idx] - price_mean) / price_std
        else:
            normalized_window[:, idx] = (window_data[:, idx] - col_stats[col]['mean']) / col_stats[col]['std']

    # 预测下一个交易日
    x_future = torch.FloatTensor(normalized_window).unsqueeze(0).to(config['training']['device'])
    current_tensor = torch.FloatTensor([current_price]).to(config['training']['device'])

    with torch.no_grad():
        return_pred, price_pred, direction_probs, _ = model(x_future, current_tensor, return_loss=False)

    future_price = price_pred.cpu().numpy()[0]
    future_probs = direction_probs.cpu().numpy()[0]
    future_dir = {0: '下跌', 1: '持平', 2: '上涨'}[np.argmax(future_probs)]

    # 计算下一个交易日日期（跳过周末和已知节假日）
    last_date = df.index[-1]
    next_date = last_date + pd.Timedelta(days=1)

    # 2026年五一假期: 5月1-5日非交易日，下一个交易日是5月6日
    if last_date.month == 4 and last_date.day == 30:
        next_date = pd.Timestamp('2026-05-06')
    else:
        # 一般情况：跳过周末
        while next_date.weekday() >= 5:  # 周六=5, 周日=6
            next_date += pd.Timedelta(days=1)

    # 添加未来一天预测到结果
    future_row = pd.DataFrame({
        'date': [next_date],
        'predicted_price': [future_price],
        'actual_price': [np.nan],  # 未来一天没有实际价格
        'error': [np.nan],
        'error_pct': [np.nan],
        'pred_dir': [future_dir],
        'actual_dir': [np.nan]
    })
    pred_df = pd.concat([pred_df, future_row], ignore_index=True)

    print(f'  未来预测日期: {next_date.strftime("%Y-%m-%d")}')
    print(f'  预测日均价: {future_price:.0f} 元/吨')
    print(f'  预测方向: {future_dir} (置信度: {future_probs[np.argmax(future_probs)]*100:.1f}%)')
    print(f'  相对前一日变化: {future_price - current_price:.0f} 元/吨')

    # 计算误差（只对有实际价格的日期）
    pred_df['error'] = pred_df['predicted_price'] - pred_df['actual_price']
    pred_df['error_pct'] = np.abs(pred_df['error'] / pred_df['actual_price']) * 100  # 误差百分比

    # 方向判断
    pred_df['pred_dir'] = pred_df['predicted_price'].diff().apply(
        lambda x: '上涨' if x > 0 else '下跌' if x < 0 else '持平'
    )
    pred_df['actual_dir'] = pred_df['actual_price'].diff().apply(
        lambda x: '上涨' if x > 0 else '下跌' if x < 0 else '持平' if pd.notna(x) else '未知'
    )

    # 保存预测结果
    pred_path = os.path.join(project_root, config['output']['prediction_path'], 'predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    print(f'预测结果已保存: {pred_path}')

    # ========== 评估指标（只对有实际价格的日期计算）==========
    pred_df_with_actual = pred_df[pred_df['actual_price'].notna()].copy()

    # 生成双布林带图表（包含未来一天预测）
    print('\n[生成双布林带交易信号图]')

    # 测试区间日期（包含未来一天的预测）
    test_start = pred_df['date'].iloc[0]
    test_end = pred_df['date'].iloc[-1]  # 包含未来一天

    # 计算测试区间信号（返回带market_states的df）
    bollinger_signals, df_with_states = generate_signals(df, start_date=str(test_start)[:10])
    bollinger_chart_signals = prepare_chart_signals(bollinger_signals, pd.DataFrame(), include_bollinger=True)

    predictions_dict = {
        'dates': pred_df['date'].tolist(),
        'prices': pred_df['predicted_price'].tolist(),
        'actuals': pred_df['actual_price'].tolist()
    }

    chart_path = os.path.join(project_root, config['output']['chart_path'])
    # 图表数据范围：到数据最后一天（不含未来预测的空白区域）
    data_end = df.index[-1]
    df_chart = df_with_states.loc[test_start:data_end]
    generate_double_bollinger_chart(
        df=df_chart,
        predictions=predictions_dict,
        signals=bollinger_chart_signals,
        output_path=chart_path,
        future_date=test_end,  # 传入未来预测日期
    )

    # 打印评估结果（只用有实际价格的数据）
    print('\n' + '='*70)
    print('【评估结果】')
    print('='*70)

    mae = np.abs(pred_df_with_actual['error']).mean()
    rmse = np.sqrt((pred_df_with_actual['error']**2).mean())
    mape = np.abs(pred_df_with_actual['error'] / pred_df_with_actual['actual_price']).mean() * 100
    max_mape = pred_df_with_actual['error_pct'].max()
    min_mape = pred_df_with_actual['error_pct'].min()
    avg_price = pred_df_with_actual['actual_price'].mean()
    lag_metrics = evaluate_lag_metrics(
        pred_df_with_actual['predicted_price'].values,
        pred_df_with_actual['actual_price'].values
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
            feature_cols=selected_feature_cols,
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
