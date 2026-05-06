"""
整合CCF历史数据与化纤邦数据到主数据集
现货价格数据来源：
- CCF: 2011-2020 (用户本地Excel)
- 化纤邦: 2024-2026 (API)
- 缺失时段(2020-2024): 用期货结算价近似，标记数据来源
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_dir = os.path.join(project_root, 'data', 'raw')

print('='*60)
print('整合现货数据（CCF + 化纤邦）')
print('='*60)

# ==================== 1. 读取主数据集 ====================
print('\n[1] 读取主数据集...')
main_path = os.path.join(project_root, 'data', 'processed', 'full_dataset.csv')
if os.path.exists(main_path):
    main_df = pd.read_csv(main_path, parse_dates=['date'], index_col='date')
    print(f'  主数据集: {len(main_df)}条, {len(main_df.columns)}列')
    print(f'  日期范围: {main_df.index.min()} ~ {main_df.index.max()}')
else:
    print('  主数据集不存在!')
    sys.exit(1)

# ==================== 2. 读取CCF数据 ====================
print('\n[2] 读取CCF历史数据...')

ccf_file = 'C:/Users/22072/OneDrive/Desktop/化纤预测/聚酯涤纶类数据更新至2020.01.23(CCF）.xlsx'

sheets_to_extract = {
    'PTA内盘': {'col': 'spot_price', 'price_col': '内盘PTA（日均价）'},
    'PTA期货': {'col': 'pta_futures_ccf', 'price_col': '日均'},
    '内盘MEG': {'col': 'meg_spot', 'price_col': '日均'},
}

ccf_data = {}
for sheet_name, config in sheets_to_extract.items():
    try:
        # 跳过第一行表头，用第二行作为列名
        df = pd.read_excel(ccf_file, sheet_name=sheet_name, header=0)
        # 过滤掉日期列中非datetime的值
        df = df[df['日期'].apply(lambda x: isinstance(x, (pd.Timestamp, datetime)))].copy()
        df['date'] = pd.to_datetime(df['日期'])
        df = df.set_index('date').sort_index()
        ccf_data[config['col']] = df[config['price_col']]
        print(f'  {sheet_name}: {len(df)}条, {df.index.min()} ~ {df.index.max()}')
    except Exception as e:
        print(f'  {sheet_name}读取失败: {str(e)[:100]}')

# ==================== 3. 读取化纤邦数据 ====================
print('\n[3] 读取化纤邦数据...')

hxb_profit_path = os.path.join(data_dir, 'product_profits.csv')
hxb_basis_path = os.path.join(data_dir, 'pta_basis.csv')

hxb_data = {}

# PTA现货均价（化纤邦）
if os.path.exists(hxb_profit_path):
    profit_df = pd.read_csv(hxb_profit_path, parse_dates=['date'])
    pta_spot = profit_df[profit_df['productName'] == 'PTA'].copy()
    pta_spot = pta_spot.set_index('date').sort_index()
    hxb_data['PTA现货_HXB'] = pta_spot['avgPrice']
    hxb_data['PTA加工费'] = pta_spot['profits']
    print(f'  化纤邦PTA现货: {len(pta_spot)}条')

# PTA基差
if os.path.exists(hxb_basis_path):
    basis_df = pd.read_csv(hxb_basis_path, parse_dates=['date'], index_col='date')
    hxb_data['PTA基差'] = basis_df['basis']
    print(f'  化纤邦基差: {len(basis_df)}条')

# ==================== 4. 合并现货数据 ====================
print('\n[4] 合并现货数据到主数据集...')

# 先创建现货价格列（初始化为NaN）
main_df['spot_price'] = np.nan
main_df['meg_spot'] = np.nan

# 填充CCF现货（2011-2020）
if 'spot_price' in ccf_data:
    ccf_spot = ccf_data['spot_price']
    ccf_spot.index = pd.to_datetime(ccf_spot.index)
    common_dates_ccf = main_df.index.intersection(ccf_spot.index)
    main_df.loc[common_dates_ccf, 'spot_price'] = ccf_spot.loc[common_dates_ccf].values
    print(f'  CCF现货填充: {len(common_dates_ccf)}条')

# 填充化纤邦现货（2024-2026）
if 'PTA现货_HXB' in hxb_data:
    hxb_spot = hxb_data['PTA现货_HXB']
    common_dates_hxb = main_df.index.intersection(hxb_spot.index)
    main_df.loc[common_dates_hxb, 'spot_price'] = hxb_spot.loc[common_dates_hxb].values
    print(f'  化纤邦现货填充: {len(common_dates_hxb)}条')

# 填充CCF MEG现货
if 'meg_spot' in ccf_data:
    meg_ccf = ccf_data['meg_spot']
    meg_ccf.index = pd.to_datetime(meg_ccf.index)
    common_dates_meg = main_df.index.intersection(meg_ccf.index)
    main_df.loc[common_dates_meg, 'meg_spot'] = meg_ccf.loc[common_dates_meg].values
    print(f'  CCF MEG现货填充: {len(common_dates_meg)}条')

# 计算基差 = 现货 - 期货结算价
main_df['basis'] = main_df['spot_price'] - main_df['settle']
print(f'  基差计算完成')

# ==================== 5. 处理缺失时段 ====================
print('\n[5] 处理缺失时段（2020-2024）...')

# 统计各时段数据来源
spot_source = pd.Series('missing', index=main_df.index)

# 标记CCF数据（2011-2020）
if 'spot_price' in ccf_data:
    ccf_dates = ccf_data['spot_price'].index
    common_ccf = main_df.index.intersection(ccf_dates)
    spot_source.loc[common_ccf] = 'CCF'
    print(f'  CCF时段: {len(common_ccf)}条 ({common_ccf.min()} ~ {common_ccf.max()})')

# 标记化纤邦数据（2024-2026）
if 'PTA现货_HXB' in hxb_data:
    hxb_dates = hxb_data['PTA现货_HXB'].index
    common_hxb = main_df.index.intersection(hxb_dates)
    spot_source.loc[common_hxb] = 'HXB'
    print(f'  化纤邦时段: {len(common_hxb)}条 ({common_hxb.min()} ~ {common_hxb.max()})')

# 统计缺失
missing_count = (spot_source == 'missing').sum()
missing_dates = main_df.index[spot_source == 'missing']
print(f'  缺失时段: {missing_count}条 ({missing_dates.min()} ~ {missing_dates.max()})')

# 添加数据来源标记列
main_df['spot_source'] = spot_source

# 对于缺失时段，用期货结算价作为近似现货价格
missing_mask = main_df['spot_price'].isna()
main_df.loc[missing_mask, 'spot_price'] = main_df.loc[missing_mask, 'settle']
print(f'  缺失时段已用期货结算价填充')

# ==================== 6. 添加加工费特征 ====================
print('\n[6] 添加PTA加工费特征...')

main_df['pta_margin'] = np.nan

# CCF没有加工费数据，用化纤邦的
if 'PTA加工费' in hxb_data:
    margin_hxb = hxb_data['PTA加工费']
    common_dates = main_df.index.intersection(margin_hxb.index)
    main_df.loc[common_dates, 'pta_margin'] = margin_hxb.loc[common_dates]
    print(f'  加工费填充: {len(common_dates)}条')

# 缺失填0
main_df['pta_margin'] = main_df['pta_margin'].fillna(0)

# ==================== 7. 保存更新后的数据集 ====================
print('\n[7] 保存更新后的数据集...')

output_path = os.path.join(project_root, 'data', 'processed', 'full_dataset.csv')
main_df.to_csv(output_path)
print(f'  已保存: {output_path}')
print(f'  总列数: {len(main_df.columns)}')

# ==================== 8. 数据覆盖统计 ====================
print('\n[8] 数据覆盖统计...')

new_features = ['spot_price', 'basis', 'pta_margin', 'meg_spot', 'spot_source']
for feat in new_features:
    if feat in main_df.columns:
        if feat == 'spot_source':
            for source in main_df[feat].unique():
                count = (main_df[feat] == source).sum()
                print(f'  {feat} ({source}): {count}条 ({count/len(main_df)*100:.1f}%)')
        else:
            valid = (main_df[feat] != 0).sum() if feat != 'spot_price' else main_df[feat].notna().sum()
            print(f'  {feat}: {valid}条有效 ({valid/len(main_df)*100:.1f}%)')

# 现货价格覆盖情况
print('\n现货价格时间覆盖:')
if 'spot_source' in main_df.columns:
    for source in ['CCF', 'HXB', 'missing']:
        if source in main_df['spot_source'].values:
            dates = main_df.index[main_df['spot_source'] == source]
            if len(dates) > 0:
                print(f'  {source}: {dates.min()} ~ {dates.max()} ({len(dates)}条)')

print('\n整合完成!')
print('='*60)