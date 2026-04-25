"""
产业链期货数据采集
获取SC原油、布伦特原油、EG乙二醇、PF短纤、PX对二甲苯期货数据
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
print('产业链期货数据采集')
print('='*60)

futures_list = {
    'SC': {'symbol': 'SC0', 'name': '上海原油'},
    'EG': {'symbol': 'EG0', 'name': '乙二醇'},
    'PF': {'symbol': 'PF0', 'name': '短纤'},
    'PX': {'symbol': 'PX0', 'name': '对二甲苯'}
}

all_data = {}

for code, info in futures_list.items():
    print(f'\n[{code}] 获取{info["name"]}数据...')
    try:
        df = ak.futures_main_sina(symbol=info['symbol'])
        df.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'oi', 'settle']
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()

        # 计算日均价
        df['avg'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

        print(f'  数据条数: {len(df)}')
        print(f'  日期范围: {df.index.min()} ~ {df.index.max()}')

        # 重命名列
        df.columns = [f'{code}_{col}' for col in df.columns]
        df = df.rename(columns={f'{code}_date': 'date'})

        all_data[code] = df
    except Exception as e:
        print(f'  获取失败: {str(e)[:100]}')
        all_data[code] = None

# 5. 获取布伦特原油数据（国际原油基准）
print('\n[BRENT] 获取布伦特原油数据...')
try:
    global_hist = ak.futures_global_hist_em()

    # 筛选布伦特原油当月连续
    brent = global_hist[global_hist['名称'].str.contains('布伦特原油当月', na=False)].copy()

    if brent.empty:
        # 尝试其他筛选方式
        brent = global_hist[global_hist['名称'].str.contains('布伦特', na=False)].copy()

    if not brent.empty:
        brent = brent.rename(columns={
            '日期': 'date',
            '开盘': 'brent_open',
            '最新价': 'brent_close',
            '最高': 'brent_high',
            '最低': 'brent_low',
            '总量': 'brent_volume'
        })

        brent['date'] = pd.to_datetime(brent['date'])
        brent = brent.set_index('date').sort_index()

        # 计算布伦特原油收益率
        brent['brent_return_1d'] = brent['brent_close'].pct_change()
        brent['brent_return_5d'] = brent['brent_close'].pct_change(5)
        brent['brent_avg'] = (brent['brent_open'] + brent['brent_high'] + brent['brent_low'] + brent['brent_close']) / 4

        print(f'  数据条数: {len(brent)}')
        print(f'  日期范围: {brent.index.min()} ~ {brent.index.max()}')

        all_data['BRENT'] = brent[['brent_open', 'brent_close', 'brent_high', 'brent_low',
                                   'brent_volume', 'brent_return_1d', 'brent_return_5d', 'brent_avg']]
    else:
        print('  未找到布伦特原油数据')
        all_data['BRENT'] = None
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')
    all_data['BRENT'] = None

# 合并所有产业链数据
print('\n[合并数据]...')
if any([df is not None for df in all_data.values()]):
    # 以PTA数据日期为基准
    pta_path = os.path.join(data_dir, 'pta_history.csv')
    if os.path.exists(pta_path):
        pta = pd.read_csv(pta_path, parse_dates=['date'], index_col='date')
        base_dates = pta.index
    else:
        # 使用最早的数据作为基准
        base_dates = None
        for code, df in all_data.items():
            if df is not None:
                if base_dates is None:
                    base_dates = df.index
                else:
                    base_dates = base_dates.union(df.index)

    # 创建合并数据框
    merged = pd.DataFrame(index=base_dates)

    for code, df in all_data.items():
        if df is not None:
            for col in df.columns:
                if col != 'date':
                    merged[col] = df[col]

    # 保存数据
    output_path = os.path.join(data_dir, 'related_futures.csv')
    merged.to_csv(output_path)
    print(f'  合并数据已保存: {output_path}')
    print(f'  总列数: {len(merged.columns)}')
    print(f'  总行数: {len(merged)}')

print('\n采集完成!')
print('='*60)