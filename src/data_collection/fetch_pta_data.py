"""
PTA期货历史数据采集
从akshare获取PTA主力合约数据（2006年至今）
包含：期货价格、现货价格、基差、价差、仓单
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import akshare as ak
from datetime import datetime
from tqdm import tqdm
import time

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_dir = os.path.join(project_root, 'data', 'raw')

print('='*60)
print('PTA期货历史数据采集')
print('='*60)

# 1. 获取PTA主力合约数据
print('\n[1] 获取PTA主力合约数据...')
pta = ak.futures_main_sina(symbol='TA0')
pta.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'oi', 'settle']
pta['date'] = pd.to_datetime(pta['date'])
pta = pta.set_index('date').sort_index()

print(f'  数据条数: {len(pta)}')
print(f'  日期范围: {pta.index.min()} ~ {pta.index.max()}')

# 2. 计算日均价
pta['avg'] = (pta['open'] + pta['high'] + pta['low'] + pta['close']) / 4
print(f'  日均价已计算')

# 3. 获取PTA现货价格和基差
print('\n[2] 获取PTA现货价格和基差...')
try:
    spot = ak.futures_spot_price_daily()
    ta_spot = spot[spot['symbol'] == 'TA'].copy()

    # 转换日期
    ta_spot['date'] = pd.to_datetime(ta_spot['date'].astype(str), format='%Y%m%d')
    ta_spot = ta_spot.set_index('date')

    # 添加现货价格和基差列
    pta['spot_price'] = ta_spot['spot_price']
    pta['near_basis'] = ta_spot['near_basis']  # 近月基差
    pta['dom_basis'] = ta_spot['dom_basis']    # 主力基差
    pta['near_basis_rate'] = ta_spot['near_basis_rate']  # 近月基差率
    pta['dom_basis_rate'] = ta_spot['dom_basis_rate']    # 主力基差率

    print(f'  现货价格条数: {len(ta_spot)}')
    print(f'  日期范围: {ta_spot.index.min()} ~ {ta_spot.index.max()}')
except Exception as e:
    print(f'  获取现货价格失败: {str(e)[:100]}')

# 4. 获取PTA近远月价差（最近60个交易日）
print('\n[3] 获取PTA近远月价差...')
try:
    end_date = datetime.now().strftime('%Y%m%d')
    date_list = pd.date_range(end=end_date, periods=60, freq='B')[::-1]

    spread_data = []
    for d in tqdm(date_list, desc='获取价差'):
        try:
            daily = ak.get_czce_daily(date=d.strftime('%Y%m%d'))
            pta_daily = daily[daily['variety'] == 'TA'].copy()

            if len(pta_daily) >= 2:
                # 主力合约（成交量最大）
                main_idx = pta_daily['volume'].idxmax()
                main_settle = pta_daily.loc[main_idx, 'settle']

                # 次主力合约
                pta_no_main = pta_daily.drop(main_idx)
                if len(pta_no_main) > 0:
                    next_idx = pta_no_main['volume'].idxmax()
                    next_settle = pta_no_main.loc[next_idx, 'settle']

                    spread_data.append({
                        'date': d,
                        'spread': main_settle - next_settle,  # 近远月价差
                        'main_oi': pta_daily.loc[main_idx, 'open_interest'] if 'open_interest' in pta_daily.columns else 0
                    })

            time.sleep(0.3)
        except:
            continue

    if spread_data:
        spread_df = pd.DataFrame(spread_data)
        spread_df['date'] = pd.to_datetime(spread_df['date'])
        spread_df = spread_df.set_index('date').sort_index()

        # 合并到pta数据
        pta['spread'] = spread_df['spread']
        pta['spread_change'] = spread_df['spread'].diff()

        print(f'  价差数据条数: {len(spread_df)}')
except Exception as e:
    print(f'  获取价差失败: {str(e)[:100]}')

# 5. 获取PTA仓单数据（最近30周）
print('\n[4] 获取PTA仓单数据...')
try:
    end_date = datetime.now().strftime('%Y%m%d')
    date_list = pd.date_range(end=end_date, periods=30, freq='W')[::-1]

    receipt_data = []
    for d in tqdm(date_list, desc='获取仓单'):
        try:
            wr = ak.futures_warehouse_receipt_czce(date=d.strftime('%Y%m%d'))

            if isinstance(wr, dict) and 'TA' in wr:
                ta_wr = wr['TA']
                if '仓单数量' in ta_wr.columns:
                    total_receipt = ta_wr['仓单数量'].replace(',', '', regex=True).astype(float).sum()
                    receipt_data.append({
                        'date': d,
                        'warehouse_receipt': total_receipt
                    })

            time.sleep(0.3)
        except:
            continue

    if receipt_data:
        receipt_df = pd.DataFrame(receipt_data)
        receipt_df['date'] = pd.to_datetime(receipt_df['date'])
        receipt_df = receipt_df.set_index('date').sort_index()

        # 合并到pta数据（周度数据，前向填充到日度）
        pta['warehouse_receipt'] = receipt_df['warehouse_receipt'].reindex(pta.index, method='ffill')
        pta['receipt_change'] = pta['warehouse_receipt'].diff()

        print(f'  仓单数据条数: {len(receipt_df)}')
except Exception as e:
    print(f'  获取仓单失败: {str(e)[:100]}')

# 6. 保存数据
output_path = os.path.join(data_dir, 'pta_history.csv')
pta.to_csv(output_path)
print(f'\n[保存] 数据已保存: {output_path}')
print(f'  总列数: {len(pta.columns)}')

# 7. 数据概览
print('\n[数据概览]')
print(pta.tail(10))

print('\n采集完成!')
print('='*60)