"""
化纤邦OpenAPI数据采集
获取PTA现货价格、产品利润、产销率等产业数据
解决基差无法获取的问题
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time

HXB_BASE_URL = "https://openapi.huaxianbang.com"
TIMEOUT = 15

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_dir = os.path.join(project_root, 'data', 'raw')

print('='*60)
print('化纤邦产业数据采集')
print('='*60)

# 1. 获取现货价格（解决基差问题）
print('\n[1] 获取现货价格数据...')
try:
    url = f"{HXB_BASE_URL}/price_center/getPriceData?dataCenterId=2"
    response = requests.get(url, timeout=TIMEOUT)

    if response.ok:
        data = response.json()
        spot_list = data.get('data', {}).get('priceCenterDataRespList', [])

        print(f'  现货价格条数: {len(spot_list)}')

        # 提取PTA现货价格
        pta_spot = None
        for item in spot_list:
            name = item.get('name', '').strip()
            if 'PTA' in name and '期货' not in name:
                pta_spot = item
                print(f'  PTA现货: {name}')
                print(f'    价格: {item.get("price")} 元/吨')
                print(f'    涨跌幅: {item.get("riseFallRatio")}%')
                print(f'    更新时间: {item.get("latestUpdateTime")}')
                break

        # 保存现货价格列表
        spot_df = pd.DataFrame(spot_list)
        spot_path = os.path.join(data_dir, 'spot_prices.csv')
        spot_df.to_csv(spot_path, index=False)
        print(f'  现货价格已保存: {spot_path}')
    else:
        print(f'  获取失败: HTTP {response.status_code}')
except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 2. 获取产品利润历史数据（PTA加工费）
print('\n[2] 获取产品利润历史数据...')
try:
    # 获取过去2年的数据
    date_end = datetime.now().strftime('%Y-%m-%d')
    date_start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')

    products = ['PTA', '涤纶POY', '涤纶FDY', '涤纶DTY', '涤纶短纤', '乙二醇']

    all_profits = []

    for p_name in products:
        try:
            params = {
                'page': '1',
                'size': '3000',
                'dateStart': date_start,
                'dateEnd': date_end,
                'productName': p_name
            }
            url = f"{HXB_BASE_URL}/v1/oprActMarketProductProfits/searchMarketProductProfits"
            response = requests.get(url, params=params, timeout=TIMEOUT)

            if response.ok:
                data = response.json()
                if data.get('data') and isinstance(data['data'], list):
                    for item in data['data']:
                        all_profits.append({
                            'productName': p_name,
                            'date': item.get('createDate', ''),
                            'avgPrice': float(item.get('avgPrice', 0)),
                            'costPrice': float(item.get('costPrice', 0)),
                            'profits': float(item.get('profits', 0)),
                            'processName': item.get('processName', '')
                        })
                    print(f'  {p_name}: {len(data["data"])}条')
            time.sleep(0.5)  # 避免请求过快
        except Exception as e:
            print(f'  {p_name}获取失败: {str(e)[:50]}')

    if all_profits:
        profit_df = pd.DataFrame(all_profits)
        profit_df['date'] = pd.to_datetime(profit_df['date'])
        profit_df = profit_df.sort_values('date')

        profit_path = os.path.join(data_dir, 'product_profits.csv')
        profit_df.to_csv(profit_path, index=False)
        print(f'  总条数: {len(profit_df)}')
        print(f'  日期范围: {profit_df["date"].min()} ~ {profit_df["date"].max()}')
        print(f'  已保存: {profit_path}')

        # 显示PTA加工费统计
        pta_profit = profit_df[profit_df['productName'] == 'PTA']
        if len(pta_profit) > 0:
            print(f'\n  PTA加工费统计:')
            print(f'    平均加工费: {pta_profit["profits"].mean():.2f} 元/吨')
            print(f'    加工费范围: {pta_profit["profits"].min():.2f} ~ {pta_profit["profits"].max():.2f}')

except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 3. 获取产销率趋势数据
print('\n[3] 获取产销率与库存趋势...')
try:
    # 尝试最近5天
    for day_offset in range(5):
        date = datetime.now() - timedelta(days=day_offset)
        index_date = date.strftime('%Y-%m-%d')

        url = f"{HXB_BASE_URL}/v1/marketTrend/getTrendForProductCategory?indexDate={index_date}"
        response = requests.get(url, timeout=TIMEOUT)

        if response.ok:
            data = response.json()
            categories = data.get('data')

            if categories and isinstance(categories, list) and len(categories) > 0:
                all_trends = []

                for category in categories:
                    cat_name = category.get('categoryName', '未知')
                    items = category.get('marketTrendRespList', [])

                    for item in items:
                        all_trends.append({
                            'productName': item.get('productName', item.get('dataName', '未知')),
                            'date': item.get('indexDate', index_date),
                            'category': cat_name,
                            'value': float(item.get('value', 0)),
                            'increaseAmt': float(item.get('increaseAmt', 0)),
                            'percentValue': float(item.get('percentValue', 0)),
                            'priceDesc': item.get('priceDesc', '')
                        })

                if all_trends:
                    trend_df = pd.DataFrame(all_trends)
                    trend_path = os.path.join(data_dir, 'market_trends.csv')
                    trend_df.to_csv(trend_path, index=False)
                    print(f'  数据条数: {len(trend_df)}')
                    print(f'  分类: {trend_df["category"].unique().tolist()}')
                    print(f'  已保存: {trend_path}')
                    break
        time.sleep(0.5)

except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

# 4. 获取期货行情实时数据
print('\n[4] 获取期货行情实时数据...')
try:
    url = f"{HXB_BASE_URL}/price_center/getPriceData?dataCenterId=1"
    response = requests.get(url, timeout=TIMEOUT)

    if response.ok:
        data = response.json()
        futures_list = data.get('data', {}).get('priceCenterDataRespList', [])

        print(f'  期货价格条数: {len(futures_list)}')

        # 提取关键期货品种
        for item in futures_list:
            name = item.get('name', '').strip()
            if any(k in name for k in ['布伦特', 'WTI', 'PTA', 'MEG', 'PX', '短纤']):
                print(f'  {name}: {item.get("price")} ({item.get("riseFallRatio")}%)')

        # 保存
        futures_df = pd.DataFrame(futures_list)
        futures_path = os.path.join(data_dir, 'futures_realtime.csv')
        futures_df.to_csv(futures_path, index=False)
        print(f'  已保存: {futures_path}')

except Exception as e:
    print(f'  获取失败: {str(e)[:100]}')

print('\n采集完成!')
print('='*60)

# 5. 生成基差数据（PTA现货 - PTA期货）
print('\n[5] 计算基差数据...')
try:
    # 读取PTA期货历史数据
    pta_path = os.path.join(data_dir, 'pta_history.csv')
    if os.path.exists(pta_path):
        pta_futures = pd.read_csv(pta_path, parse_dates=['date'], index_col='date')

        # 读取PTA利润数据（包含现货均价）
        profit_path = os.path.join(data_dir, 'product_profits.csv')
        if os.path.exists(profit_path):
            profits = pd.read_csv(profit_path, parse_dates=['date'])
            pta_spot = profits[profits['productName'] == 'PTA']

            if len(pta_spot) > 0:
                # 合并计算基差
                pta_spot = pta_spot.set_index('date')

                # 对齐日期
                common_dates = pta_futures.index.intersection(pta_spot.index)

                if len(common_dates) > 0:
                    basis_df = pd.DataFrame(index=common_dates)
                    basis_df['futures_settle'] = pta_futures.loc[common_dates, 'settle']
                    basis_df['spot_avg'] = pta_spot.loc[common_dates, 'avgPrice']
                    basis_df['basis'] = basis_df['spot_avg'] - basis_df['futures_settle']

                    basis_path = os.path.join(data_dir, 'pta_basis.csv')
                    basis_df.to_csv(basis_path)

                    print(f'  基差数据条数: {len(basis_df)}')
                    print(f'  平均基差: {basis_df["basis"].mean():.2f} 元/吨')
                    print(f'  基差范围: {basis_df["basis"].min():.2f} ~ {basis_df["basis"].max():.2f}')
                    print(f'  已保存: {basis_path}')
                else:
                    print('  日期无交集，无法计算基差')
            else:
                print('  无PTA利润数据')
        else:
            print(f'  利润数据文件不存在: {profit_path}')
    else:
        print(f'  PTA期货数据不存在: {pta_path}')

except Exception as e:
    print(f'  计算失败: {str(e)[:100]}')