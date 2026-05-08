"""
特征工程脚本
按指标使用文档要求计算特征
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np

from src.indicators.jmf_bands import calculate_jmf_bands

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
processed_dir = os.path.join(project_root, 'data', 'processed')

print('='*60)
print('特征工程 - 按指标使用文档计算')
print('='*60)

# 1. 加载合并后的数据
print('\n[加载数据]')
df = pd.read_csv(os.path.join(processed_dir, 'full_dataset.csv'), parse_dates=['date'], index_col='date')
print(f'  原始数据: {len(df)}条, {len(df.columns)}列')

# 2. 计算技术指标（基于PTA日均价）
print('\n[计算技术指标]')

price = df['avg'].copy()

# 移动平均线
for window in [5, 10, 20, 30, 60]:
    df[f'ma{window}'] = price.rolling(window).mean()
    df[f'ma{window}_ratio'] = price / df[f'ma{window}'] - 1

print('  MA5/10/20/30/60 + 偏离率计算完成')

# 布林带（双布林带系统）
for sigma in [1.2, 1.8]:
    sigma_name = f'{sigma}'.replace('.', '_')
    df[f'upper_{sigma_name}s'] = df['ma20'] + sigma * price.rolling(20).std()
    df[f'lower_{sigma_name}s'] = df['ma20'] - sigma * price.rolling(20).std()
    df[f'pct_b_{sigma_name}s'] = (price - df[f'lower_{sigma_name}s']) / (df[f'upper_{sigma_name}s'] - df[f'lower_{sigma_name}s'])
    df[f'bw_{sigma_name}s'] = (df[f'upper_{sigma_name}s'] - df[f'lower_{sigma_name}s']) / df['ma20'] * 100

print('  双布林带(1.2σ/1.8σ)计算完成')

df = calculate_jmf_bands(df)
print('  JMF ATR拖尾上下轨计算完成')

# RSI
def calc_rsi(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['rsi_14'] = calc_rsi(price)
print('  RSI_14计算完成')

# 波动率
for window in [5, 10, 20]:
    df[f'volatility_{window}d'] = price.pct_change().rolling(window).std() * 100
print('  波动率计算完成')

# 收益率
for window in [1, 5, 10, 20]:
    df[f'return_{window}d'] = price.pct_change(window) * 100
print('  收益率计算完成')

# MA20斜率（用于信号判断）
df['ma20_slope'] = df['ma20'].diff()
df['ma20_slope_3d'] = df['ma20_slope'].rolling(3).mean()
print('  MA20斜率计算完成')

# BandWidth变化率
df['bw_change_3d'] = df['bw_1_8s'].rolling(3).apply(
    lambda x: (x.iloc[-1] - x.iloc[0]) / x.iloc[0] * 100 if x.iloc[0] > 0 else 0
)
print('  BandWidth变化率计算完成')

# 持仓量变化率（文档要求的技术类特征）
# 注意：pct_change可能产生inf（除零），需要替换
df['oi_change'] = df['oi'].pct_change() * 100
df['oi_change_5d'] = df['oi'].pct_change(5) * 100
# 替换inf为nan，后续统一填充
df['oi_change'] = df['oi_change'].replace([np.inf, -np.inf], np.nan)
df['oi_change_5d'] = df['oi_change_5d'].replace([np.inf, -np.inf], np.nan)
print('  持仓量变化率计算完成（已处理inf）')

# 3. 计算利润指标（按文档要求）
print('\n[计算利润指标 - 按文档要求]')

# PTA加工费 = PTA价格 - PX价格 × 0.655（汇率调整系数）
# 文档：PTA理论成本 = PX×1.05 + 加工费(150~200元/吨)
if 'PX_avg' in df.columns:
    # 加工费 = PTA售价 - PX成本 × 汇率调整
    df['pta_processing_margin'] = price - df['PX_avg'] * 0.655
    print('  PTA加工费计算完成 (PTA价格 - PX×0.655)')

    # 文档建议：利润滚动均值 + 变化率组合
    df['margin_ma5'] = df['pta_processing_margin'].rolling(5).mean()
    df['margin_change'] = df['pta_processing_margin'].diff()
    df['margin_change_rate'] = df['pta_processing_margin'].pct_change() * 100
    print('  加工费滚动均值+变化率计算完成')

    # 文档建议：利润滞后项 (lag1, lag3, lag5)
    df['margin_lag1'] = df['pta_processing_margin'].shift(1)
    df['margin_lag3'] = df['pta_processing_margin'].shift(3)
    df['margin_lag5'] = df['pta_processing_margin'].shift(5)
    print('  加工费滞后项(lag1/3/5)计算完成')
else:
    print('  PX数据不存在，跳过PTA加工费')

# 涤纶利润 = PF价格 - 0.86×PTA - 0.34×EG - 500
if 'PF_avg' in df.columns and 'EG_avg' in df.columns:
    df['pf_profit'] = df['PF_avg'] - 0.86 * price - 0.34 * df['EG_avg'] - 500
    df['pf_profit_ma5'] = df['pf_profit'].rolling(5).mean()
    df['pf_profit_change'] = df['pf_profit'].diff()
    print('  涤纶利润+滚动均值计算完成')
else:
    print('  PF/EG数据不存在，跳过涤纶利润')

# 4. 成本端指标（按文档滞后要求）
print('\n[计算成本端指标 - 按文档滞后要求]')

# 文档：原油滞后1-3日（炼厂加工周期）
if 'SC_avg' in df.columns:
    # 原油滞后1日（文档要求lag1）
    df['sc_lag1'] = df['SC_avg'].shift(1)
    df['sc_lag3'] = df['SC_avg'].shift(3)
    # 原油收益率
    df['sc_return_1d'] = df['SC_avg'].pct_change() * 100
    df['sc_return_5d'] = df['SC_avg'].pct_change(5) * 100
    # 原油波动率
    df['sc_volatility_5d'] = df['SC_avg'].pct_change().rolling(5).std() * 100
    print('  SC原油滞后项(lag1/3)计算完成')

# PX即期（文档要求lag0）
if 'PX_avg' in df.columns:
    df['px_return_1d'] = df['PX_avg'].pct_change() * 100
    df['px_volatility_5d'] = df['PX_avg'].pct_change().rolling(5).std() * 100
    print('  PX即期收益率计算完成')

# 5. 宏观端指标（按文档要求）
print('\n[计算宏观端指标 - 按文档要求]')

# 文档：美元指数对数变化率
if 'dollar_rate' in df.columns:
    df['dollar_log_change'] = np.log(df['dollar_rate']).diff()
    df['dollar_change_rate'] = df['dollar_rate'].pct_change() * 100
    print('  美元对数变化率计算完成')

# 文档：商品指数变化率
if 'commodity_index' in df.columns:
    df['commodity_change_rate'] = df['commodity_index'].pct_change() * 100
    df['commodity_ma5'] = df['commodity_index'].rolling(5).mean()
    print('  商品指数变化率计算完成')

# 能化指数变化率
if 'energy_index' in df.columns:
    df['energy_change_rate'] = df['energy_index'].pct_change() * 100
    print('  能化指数变化率计算完成')

# 6. 产业链相对价格
print('\n[计算产业链相对价格]')

if 'SC_avg' in df.columns:
    df['pta_sc_ratio'] = price / df['SC_avg']
    print('  PTA/SC比值计算完成')

if 'EG_avg' in df.columns:
    df['pta_eg_ratio'] = price / df['EG_avg']
    df['eg_return_1d'] = df['EG_avg'].pct_change() * 100
    print('  PTA/EG比值计算完成')

if 'PF_avg' in df.columns:
    df['pta_pf_ratio'] = price / df['PF_avg']
    print('  PTA/PF比值计算完成')

# 7. 时间特征 + 交易日间隔特征
print('\n[添加时间特征]')
df['weekday'] = df.index.weekday
df['month'] = df.index.month
df['quarter'] = df.index.quarter
print('  时间特征添加完成')

# 交易日间隔特征（识别周末/节假日后的第一天）
print('\n[添加交易日间隔特征]')
# 计算距离上一个交易日的天数
dates = df.index.to_series()
days_diff = dates.diff().dt.days
df['days_since_last_trade'] = days_diff.fillna(1).astype(int)

# 是否是周一（周末后第一个交易日）
df['is_monday'] = (df['weekday'] == 0).astype(int)

# 是否是长假后第一个交易日（距离上次交易>=3天，如春节后）
df['is_after_holiday'] = (df['days_since_last_trade'] >= 3).astype(int)

# 周内位置（周一=0, 周五=4，用于识别周初vs周末效应）
df['week_position'] = df['weekday'] / 4  # 归一化到0-1

print(f'  交易日间隔特征添加完成')
print(f'    周一日数: {df["is_monday"].sum()} ({df["is_monday"].mean()*100:.1f}%)')
print(f'    长假后日数: {df["is_after_holiday"].sum()} ({df["is_after_holiday"].mean()*100:.1f}%)')
print(f'    平均间隔: {df["days_since_last_trade"].mean():.2f}天')

# 8. 处理缺失值和无穷值
print('\n[缺失值和无穷值处理]')
missing_before = df.isnull().sum().sum()
inf_before = (df == np.inf).sum().sum() + (df == -np.inf).sum().sum()
print(f'  处理前缺失值: {missing_before}, 无穷值: {inf_before}')

# 替换所有inf为nan
df = df.replace([np.inf, -np.inf], np.nan)

# 前向填充 + 后向填充
df = df.ffill().bfill()

# 产业链期货早期数据可能全部缺失（期货尚未上市）
# 按文档建议：用0填充缺失的早期数据，保持训练数据从2006年开始
for col in df.columns:
    if df[col].isnull().any():
        if any(code in col for code in ['SC_', 'EG_', 'PF_', 'PX_', 'NR_', 'LU_',
                                          'pta_sc', 'pta_eg', 'pta_pf',
                                          'pta_processing', 'pf_profit', 'margin_',
                                          'sc_', 'px_', 'commodity_', 'energy_',
                                          'brent_']):
            df[col] = df[col].fillna(0)

missing_after = df.isnull().sum().sum()
print(f'  处理后缺失值: {missing_after}')

# 9. 保存增强后的数据
print('\n[保存数据]')
output_path = os.path.join(processed_dir, 'full_dataset.csv')
df.to_csv(output_path)
print(f'  数据已保存: {output_path}')

# 更新特征列表
feature_list_path = os.path.join(processed_dir, 'feature_list.txt')
with open(feature_list_path, 'w', encoding='utf-8') as f:
    for i, col in enumerate(df.columns, 1):
        f.write(f'{i}. {col}\n')
print(f'  特征列表已更新: {feature_list_path}')

# 10. 特征概览
print('\n[特征概览]')
print(f'总特征数: {len(df.columns)}')

# 按文档分类统计
cost_cols = [c for c in df.columns if any(prefix in c for prefix in ['SC_', 'PX_', 'sc_', 'px_', 'brent_', 'pta_sc', 'pta_px'])]
margin_cols = [c for c in df.columns if 'margin' in c or 'processing' in c]
profit_cols = [c for c in df.columns if 'profit' in c]
macro_cols = [c for c in df.columns if any(prefix in c for prefix in ['dollar_', 'commodity_', 'energy_'])]
tech_cols = [c for c in df.columns if any(prefix in c for prefix in ['ma', 'upper', 'lower', 'pct_b', 'bw', 'rsi', 'volatility', 'return', 'slope', 'change', 'oi_'])]
time_cols = [c for c in df.columns if any(prefix in c for prefix in ['weekday', 'month', 'quarter'])]

print(f'  成本端: {len(cost_cols)}个')
print(f'  利润端(加工费): {len(margin_cols)}个')
print(f'  利润端(涤纶): {len(profit_cols)}个')
print(f'  宏观端: {len(macro_cols)}个')
print(f'  技术类: {len(tech_cols)}个')
print(f'  时间特征: {len(time_cols)}个')

print('\n特征工程完成!')
print('='*60)
