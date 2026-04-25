"""
数据合并脚本
将PTA、产业链期货、宏观数据合并为完整数据集
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_dir = os.path.join(project_root, 'data', 'raw')
processed_dir = os.path.join(project_root, 'data', 'processed')

print('='*60)
print('数据合并')
print('='*60)

# 1. 加载所有数据
print('\n[加载数据]')

pta_path = os.path.join(data_dir, 'pta_history.csv')
related_path = os.path.join(data_dir, 'related_futures.csv')
macro_path = os.path.join(data_dir, 'macro_data.csv')

pta = pd.read_csv(pta_path, parse_dates=['date'], index_col='date') if os.path.exists(pta_path) else None
related = pd.read_csv(related_path, parse_dates=['date'], index_col='date') if os.path.exists(related_path) else None
macro = pd.read_csv(macro_path, parse_dates=['date'], index_col='date') if os.path.exists(macro_path) else None

if pta is None:
    print('错误: PTA数据不存在，请先运行fetch_pta_data.py')
    sys.exit(1)

print(f'  PTA数据: {len(pta)}条, {len(pta.columns)}列')
if related is not None:
    print(f'  产业链数据: {len(related)}条, {len(related.columns)}列')
if macro is not None:
    print(f'  宏观数据: {len(macro)}条, {len(macro.columns)}列')

# 2. 以PTA日期为基准合并
print('\n[合并数据]')
full_df = pta.copy()

if related is not None:
    # 重置索引合并
    related = related.reindex(full_df.index)
    for col in related.columns:
        full_df[col] = related[col]

if macro is not None:
    macro = macro.reindex(full_df.index)
    for col in macro.columns:
        full_df[col] = macro[col]

print(f'  合并后数据: {len(full_df)}条, {len(full_df.columns)}列')
print(f'  日期范围: {full_df.index.min()} ~ {full_df.index.max()}')

# 3. 缺失值处理
print('\n[缺失值处理]')
missing_before = full_df.isnull().sum().sum()
print(f'  合并前缺失值: {missing_before}')

# 前向填充 + 后向填充
full_df = full_df.ffill().bfill()

# 产业链期货早期数据可能全部缺失，用0填充
for col in full_df.columns:
    if full_df[col].isnull().any():
        # 检查是否是产业链期货（2006年时还不存在）
        if any(code in col for code in ['SC_', 'EG_', 'PF_', 'PX_']):
            full_df[col] = full_df[col].fillna(0)

missing_after = full_df.isnull().sum().sum()
print(f'  处理后缺失值: {missing_after}')

# 4. 保存完整数据集
output_path = os.path.join(processed_dir, 'full_dataset.csv')
full_df.to_csv(output_path)
print(f'\n  完整数据集已保存: {output_path}')

# 5. 生成特征列表
feature_list_path = os.path.join(processed_dir, 'feature_list.txt')
with open(feature_list_path, 'w', encoding='utf-8') as f:
    for i, col in enumerate(full_df.columns, 1):
        f.write(f'{i}. {col}\n')
print(f'  特征列表已保存: {feature_list_path}')

# 6. 数据概览
print('\n[数据概览]')
print(f'总特征数: {len(full_df.columns)}')
print('\n特征分类:')
pta_cols = [c for c in full_df.columns if not any(code in c for code in ['SC_', 'EG_', 'PF_', 'PX_', 'energy_', 'dollar_', 'crude_'])]
related_cols = [c for c in full_df.columns if any(code in c for code in ['SC_', 'EG_', 'PF_', 'PX_'])]
macro_cols = [c for c in full_df.columns if any(code in c for code in ['energy_', 'dollar_', 'crude_'])]

print(f'  PTA期货: {len(pta_cols)}个')
print(f'  产业链期货: {len(related_cols)}个')
print(f'  宏观指标: {len(macro_cols)}个')

print('\n合并完成!')
print('='*60)