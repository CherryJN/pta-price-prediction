"""
宏观数据采集
获取能化指数、商品价格指数、美元汇率、原油库存等宏观数据
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import akshare as ak
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_dir = os.path.join(project_root, 'data', 'raw')

print('='*60)
print('宏观数据采集')
print('='*60)

all_macro = {}

# 1. 能化指数
print('\n[1] 能化指数...')
try:
    energy = ak.macro_china_energy_index()
    # 检查列数并处理
    if len(energy.columns) >= 2:
        energy = energy.iloc[:, :2]
        energy.columns = ['date', 'energy_index']
        energy['date'] = pd.to_datetime(energy['date'])
        energy = energy.set_index('date').sort_index()
        print(f'  数据条数: {len(energy)}')
        print(f'  日期范围: {energy.index.min()} ~ {energy.index.max()}')
        all_macro['energy'] = energy
    else:
        print(f'  数据列数不正确，跳过')
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 2. 南华商品价格指数
print('\n[2] 南华商品价格指数...')
try:
    commodity = ak.macro_china_commodity_price_index()
    commodity = commodity.rename(columns={
        '日期': 'date',
        '最新值': 'commodity_index'
    })
    commodity['date'] = pd.to_datetime(commodity['date'])
    commodity = commodity.set_index('date').sort_index()

    # 计算变化率
    commodity['commodity_index_change'] = commodity['commodity_index'].pct_change()

    print(f'  数据条数: {len(commodity)}')
    print(f'  日期范围: {commodity.index.min()} ~ {commodity.index.max()}')
    all_macro['commodity'] = commodity[['commodity_index', 'commodity_index_change']]
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 3. 美元汇率
print('\n[3] 美元汇率...')
try:
    dollar = ak.currency_boc_safe()
    dollar = dollar[['日期', '美元']]
    dollar.columns = ['date', 'dollar_rate']
    dollar['date'] = pd.to_datetime(dollar['date'])
    dollar = dollar.set_index('date').sort_index()
    print(f'  数据条数: {len(dollar)}')
    print(f'  日期范围: {dollar.index.min()} ~ {dollar.index.max()}')
    all_macro['dollar'] = dollar
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 4. 美国原油库存
print('\n[4] 美国原油库存...')
try:
    crude_stock = ak.macro_usa_api_crude_stock()
    # 检查列数并处理
    if len(crude_stock.columns) >= 2:
        crude_stock = crude_stock.iloc[:, :2]
        crude_stock.columns = ['date', 'crude_stock']
        crude_stock['date'] = pd.to_datetime(crude_stock['date'])
        crude_stock = crude_stock.set_index('date').sort_index()
        print(f'  数据条数: {len(crude_stock)}')
        print(f'  日期范围: {crude_stock.index.min()} ~ {crude_stock.index.max()}')
        all_macro['crude_stock'] = crude_stock
    else:
        print(f'  数据列数不正确，跳过')
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 合并宏观数据
print('\n[合并数据]...')
pta_path = os.path.join(data_dir, 'pta_history.csv')
if os.path.exists(pta_path):
    pta = pd.read_csv(pta_path, parse_dates=['date'], index_col='date')
    base_dates = pta.index
else:
    base_dates = None
    for name, df in all_macro.items():
        if df is not None and base_dates is None:
            base_dates = df.index
        elif df is not None:
            base_dates = base_dates.union(df.index)

if base_dates is not None:
    merged = pd.DataFrame(index=base_dates)

    for name, df in all_macro.items():
        if df is not None:
            for col in df.columns:
                merged[col] = df[col]

    # 保存数据
    output_path = os.path.join(data_dir, 'macro_data.csv')
    merged.to_csv(output_path)
    print(f'  合并数据已保存: {output_path}')
    print(f'  总列数: {len(merged.columns)}')
    print(f'  总行数: {len(merged)}')

print('\n采集完成!')
print('='*60)