"""
双布林带可视化模块
参考原项目 double_bollinger_bands.png 风格
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
sys.stdout.reconfigure(encoding='utf-8')

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK HK', 'Noto Sans CJK SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def prepare_chart_signals(
    original_signals: Dict,
    jmf_signal_df: pd.DataFrame,
    *,
    include_bollinger: bool = True,
) -> Dict:
    """Return chart signals for the active Bollinger rule set.

    JMF signal data is accepted for backward-compatible callers, but it is no
    longer included in active chart payloads because it is treated only as a
    comparison rule in the paper.
    """
    chart_signals = dict(original_signals or {}) if include_bollinger else {}
    chart_signals['outer'] = chart_signals.get('outer', []) if include_bollinger else []
    chart_signals['inner'] = chart_signals.get('inner', []) if include_bollinger else []
    return chart_signals


def generate_dashboard_bollinger_chart(df: pd.DataFrame,
                                       signals: Dict,
                                       output_path: str,
                                       title: str = '\u0050\u0054\u0041\u671f\u8d27\u4ef7\u683c\u9884\u6d4b - \u53cc\u5e03\u6797\u5e26\u4ea4\u6613\u7cfb\u7edf'):
    """Generate the single-panel Bollinger chart used by the dashboard.

    This output intentionally excludes JMF overlays and prediction markers so
    the live dashboard focuses only on the Bollinger buy/sell points.
    """
    x_dates = [str(d)[:10] for d in df.index]
    x_idx = list(range(len(df)))

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, ax1 = plt.subplots(1, 1, figsize=(20, 8))

    if 'market_states' in df.columns:
        for i, state in enumerate(df['market_states'].values):
            ax1.axvspan(
                i - 0.5,
                i + 0.5,
                ymin=0,
                ymax=0.04,
                alpha=0.6,
                color='red' if state == 'trend' else 'green',
            )

    ax1.fill_between(
        x_idx,
        df['lower_1_8s'].values,
        df['upper_1_8s'].values,
        alpha=0.15,
        color='gray',
        label='\u5916\u5c42\u5e03\u6797\u5e26(1.8\u03c3)',
    )
    ax1.fill_between(
        x_idx,
        df['lower_1_2s'].values,
        df['upper_1_2s'].values,
        alpha=0.25,
        color='lightblue',
        label='\u5185\u5c42\u5e03\u6797\u5e26(1.2\u03c3)',
    )
    ax1.plot(x_idx, df['upper_1_8s'].values, 'g-', linewidth=2, label='\u5916\u5c42\u4e0a\u8f68(1.8\u03c3)')
    ax1.plot(x_idx, df['lower_1_8s'].values, 'r-', linewidth=2, label='\u5916\u5c42\u4e0b\u8f68(1.8\u03c3)')
    ax1.plot(x_idx, df['upper_1_2s'].values, 'g--', linewidth=1, alpha=0.7, label='\u5185\u5c42\u4e0a\u8f68(1.2\u03c3)')
    ax1.plot(x_idx, df['lower_1_2s'].values, 'r--', linewidth=1, alpha=0.7, label='\u5185\u5c42\u4e0b\u8f68(1.2\u03c3)')
    ax1.plot(x_idx, df['ma20'].values, color='orange', linewidth=2, label='\u4e2d\u8f68(MA20)')
    ax1.plot(x_idx, df['avg'].values, 'b-', linewidth=2.5, label='\u771f\u5b9e\u65e5\u5747\u4ef7')

    if signals and 'outer' in signals:
        for sig in signals['outer']:
            idx = sig['idx']
            price = sig['price']
            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, color='green', s=300, marker='^',
                            zorder=10, edgecolors='black', linewidths=1.5)
                ax1.annotate(
                    f"\u5916\u5c42\u4e70\u5165\n{str(sig['date'])[:10]}",
                    xy=(idx, price),
                    xytext=(idx + 2, price + 350),
                    fontsize=8,
                    weight='bold',
                    color='darkgreen',
                    ha='left',
                    va='bottom',
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85),
                )
            else:
                ax1.scatter(idx, price, color='red', s=300, marker='v',
                            zorder=10, edgecolors='black', linewidths=1.5)
                ax1.annotate(
                    f"\u5916\u5c42\u5356\u51fa\n{str(sig['date'])[:10]}",
                    xy=(idx, price),
                    xytext=(idx + 2, price - 350),
                    fontsize=8,
                    weight='bold',
                    color='darkred',
                    ha='left',
                    va='top',
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.85),
                )

    if signals and 'inner' in signals:
        for sig in signals['inner']:
            idx = sig['idx']
            price = sig['price']
            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, color='limegreen', s=100, marker='o',
                            zorder=8, edgecolors='green', linewidths=1, alpha=0.7)
                ax1.annotate(
                    '\u5185\u4e70',
                    xy=(idx, price),
                    xytext=(idx + 0.3, price + 150),
                    fontsize=7,
                    color='green',
                    ha='left',
                    va='bottom',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
                )
            else:
                ax1.scatter(idx, price, color='tomato', s=100, marker='o',
                            zorder=8, edgecolors='red', linewidths=1, alpha=0.7)
                ax1.annotate(
                    '\u5185\u5356',
                    xy=(idx, price),
                    xytext=(idx + 0.3, price - 150),
                    fontsize=7,
                    color='red',
                    ha='left',
                    va='top',
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5),
                )

    ax1.set_xlim(-0.5, len(df) + 0.5)
    tick_positions = list(range(0, len(df), 7))
    if len(df) and (len(df) - 1) not in tick_positions:
        tick_positions.append(len(df) - 1)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([x_dates[i] for i in tick_positions], rotation=45, ha='right')
    ax1.set_ylabel('\u4ef7\u683c (\u5143/\u5428)', fontsize=12)
    ax1.set_title(title, fontsize=14, weight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.legend(loc='upper left', fontsize=8, bbox_to_anchor=(0, 1))

    if signals:
        outer_count = len(signals.get('outer', []))
        inner_count = len(signals.get('inner', []))
        stats = f"\u3010\u7edf\u8ba1\u3011\n\u5e03\u6797\u5916\u5c42:{outer_count}\u4e2a\n\u5e03\u6797\u5185\u5c42:{inner_count}\u4e2a"
        ax1.text(
            0.28,
            0.97,
            stats,
            transform=ax1.transAxes,
            fontsize=8,
            va='top',
            ha='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
        )

    legend_text = "\u3010\u4fe1\u53f7\u56fe\u4f8b\u3011\n\u25b2/\u25bc \u5e03\u6797\u5916\u5c42\n\u25cf \u5e03\u6797\u5185\u5c42\n\u5e95\u90e8: \u7ea2=\u8d8b\u52bf / \u7eff=\u9707\u8361"
    ax1.text(
        0.52,
        0.97,
        legend_text,
        transform=ax1.transAxes,
        fontsize=8,
        va='top',
        ha='left',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f'Dashboard Bollinger chart saved: {output_path}')
    return fig


def generate_double_bollinger_chart(df: pd.DataFrame,
                                     predictions: Dict,
                                     signals: Dict,
                                     output_path: str,
                                     future_date: str = None,
                                     title: str = 'PTA期货价格预测 - 双布林带交易系统',
                                     show_jmf: bool = True):
    """
    生成双布林带交易信号图表（参考原项目风格）

    Args:
        df: 包含布林带数据的DataFrame
        predictions: 预测结果 {'dates': [], 'prices': [], 'actuals': []}
        signals: 交易信号 {'outer': [], 'inner': []}
        output_path: 输出路径
        future_date: 未来预测日期（用于图表标注）
        title: 图表标题
    """
    # 准备数据
    x_dates = [str(d)[:10] for d in df.index]
    x_idx = list(range(len(df)))

    # 创建图表（3行布局）
    fig, axes = plt.subplots(3, 1, figsize=(20, 14))

    # ===== 上图：双布林带价格通道 =====
    ax1 = axes[0]

    # 市场状态背景条
    if 'market_states' in df.columns:
        for i, state in enumerate(df['market_states'].values):
            ax1.axvspan(i-0.5, i+0.5, ymin=0, ymax=0.04, alpha=0.6,
                        color='red' if state == 'trend' else 'green')

    # 外层布林带填充（浅灰色）
    ax1.fill_between(x_idx, df['lower_1_8s'].values, df['upper_1_8s'].values,
                     alpha=0.15, color='gray', label='外层布林带(1.8σ)')

    # 内层布林带填充（浅蓝色）
    ax1.fill_between(x_idx, df['lower_1_2s'].values, df['upper_1_2s'].values,
                     alpha=0.25, color='lightblue', label='内层布林带(1.2σ)')

    # 外层轨道线（粗线）
    ax1.plot(x_idx, df['upper_1_8s'].values, 'g-', linewidth=2, label='外层上轨(1.8σ)')
    ax1.plot(x_idx, df['lower_1_8s'].values, 'r-', linewidth=2, label='外层下轨(1.8σ)')

    # 内层轨道线（细虚线）
    ax1.plot(x_idx, df['upper_1_2s'].values, 'g--', linewidth=1, alpha=0.7, label='内层上轨(1.2σ)')
    ax1.plot(x_idx, df['lower_1_2s'].values, 'r--', linewidth=1, alpha=0.7, label='内层下轨(1.2σ)')

    # 中轨MA20（橙色粗线）
    ax1.plot(x_idx, df['ma20'].values, color='orange', linewidth=2, label='中轨(MA20)')

    if show_jmf and 'jmf_upper' in df.columns and 'jmf_lower' in df.columns:
        ax1.fill_between(
            x_idx,
            df['jmf_lower'].values,
            df['jmf_upper'].values,
            facecolor='#f9c74f',
            edgecolor='#b45f06',
            alpha=0.12,
            hatch='////',
            linewidth=0.0,
            label='JMF ATR拖尾区域',
            zorder=1.4,
        )
        ax1.plot(
            x_idx,
            df['jmf_upper'].values,
            color='#c96f00',
            linewidth=2.8,
            linestyle=(0, (6, 2, 1, 2)),
            label='JMF上轨',
            zorder=4,
        )
        ax1.plot(
            x_idx,
            df['jmf_lower'].values,
            color='#6f42c1',
            linewidth=2.8,
            linestyle=(0, (6, 2, 1, 2)),
            label='JMF下轨',
            zorder=4,
        )

    # LSTM预测线（紫色虚线）
    if predictions and 'dates' in predictions:
        pred_dates = predictions['dates']
        pred_prices = predictions['prices']
        pred_actuals = predictions.get('actuals', [])

        # 转换预测日期为索引（只处理有实际数据的日期）
        pred_x_idx = []
        pred_prices_in_data = []
        for i, d in enumerate(pred_dates):
            d_str = str(d)[:10] if hasattr(d, '__str__') else d
            if d_str in [str(idx)[:10] for idx in df.index]:
                # 找到在df中的索引
                for idx_pos, idx_date in enumerate(df.index):
                    if str(idx_date)[:10] == d_str:
                        pred_x_idx.append(idx_pos)
                        pred_prices_in_data.append(pred_prices[i])
                        break

        # 绘制已有数据的预测线
        if pred_x_idx:
            ax1.plot(pred_x_idx, pred_prices_in_data, 'm--', linewidth=2.5, label='LSTM预测')

        # 绘制未来一天预测（超出数据范围）
        if len(pred_prices) > len(pred_x_idx):
            # 未来预测点
            future_idx = len(df)  # 在图表末尾
            future_price = pred_prices[-1]

            # 连接线和预测点
            if pred_x_idx:
                ax1.plot([pred_x_idx[-1], future_idx],
                         [pred_prices_in_data[-1], future_price],
                         'm--', linewidth=2.5, alpha=0.6)

            # 未来预测点（大星形）
            ax1.scatter(future_idx, future_price, color='magenta', s=200, marker='*',
                       zorder=10, edgecolors='black', linewidths=1.5)

            # 未来预测标签
            future_label = f'明日预测\n{future_price:.0f}'
            if future_date:
                future_label = f'{str(future_date)[:10]}预测\n{future_price:.0f}'
            ax1.annotate(future_label,
                        xy=(future_idx, future_price), xytext=(future_idx-2, future_price+200),
                        fontsize=9, weight='bold', color='purple',
                        ha='right', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.9))

    # 真实日均价（蓝色实线）
    ax1.plot(x_idx, df['avg'].values, 'b-', linewidth=2.5, label='真实日均价')

    # ===== 标注外层信号（大图标，必须操作）=====
    if signals and 'outer' in signals:
        for sig in signals['outer']:
            idx = sig['idx']
            price = sig['price']

            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, color='green', s=300, marker='^',
                           zorder=10, edgecolors='black', linewidths=1.5)
                ax1.annotate(f"外层买入\n{str(sig['date'])[:10]}",
                            xy=(idx, price), xytext=(idx+2, price+350),
                            fontsize=8, weight='bold', color='darkgreen',
                            ha='left', va='bottom',
                            arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85))
            else:
                ax1.scatter(idx, price, color='red', s=300, marker='v',
                           zorder=10, edgecolors='black', linewidths=1.5)
                ax1.annotate(f"外层卖出\n{str(sig['date'])[:10]}",
                            xy=(idx, price), xytext=(idx+2, price-350),
                            fontsize=8, weight='bold', color='darkred',
                            ha='left', va='top',
                            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.85))

    # ===== 标注内层信号（小图标，可选操作）=====
    if signals and 'inner' in signals:
        for sig in signals['inner']:
            idx = sig['idx']
            price = sig['price']

            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, color='limegreen', s=100, marker='o',
                           zorder=8, edgecolors='green', linewidths=1, alpha=0.7)
                ax1.annotate(f"内买",
                            xy=(idx, price), xytext=(idx+0.3, price+150),
                            fontsize=7, color='green',
                            ha='left', va='bottom',
                            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
            else:
                ax1.scatter(idx, price, color='tomato', s=100, marker='o',
                           zorder=8, edgecolors='red', linewidths=1, alpha=0.7)
                ax1.annotate(f"内卖",
                            xy=(idx, price), xytext=(idx+0.3, price-150),
                            fontsize=7, color='red',
                            ha='left', va='top',
                            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

    # ===== 标注JMF拖尾通道信号（独立形状和颜色）=====
    if show_jmf and signals and 'jmf' in signals:
        for sig in signals['jmf']:
            idx = sig['idx']
            price = sig.get('price')
            band_price = sig.get('band_price', price)
            if idx < 0 or idx >= len(df) or pd.isna(price):
                continue

            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, facecolors='none', edgecolors='#c96f00',
                            s=260, marker='D', linewidths=2.4, zorder=12)
                ax1.annotate(f"JMF买入\n{str(sig['date'])[:10]}\n价:{price:.0f} 轨:{band_price:.0f}",
                            xy=(idx, price), xytext=(idx+1.2, price+260),
                            fontsize=8, weight='bold', color='#9a4d00',
                            ha='left', va='bottom',
                            arrowprops=dict(arrowstyle='-|>', color='#c96f00', lw=1.4),
                            bbox=dict(boxstyle='round', facecolor='#fff2cc',
                                      edgecolor='#c96f00', alpha=0.9))
            else:
                ax1.scatter(idx, price, color='#6f42c1', s=280, marker='X',
                            linewidths=1.4, zorder=12)
                ax1.annotate(f"JMF卖出\n{str(sig['date'])[:10]}\n价:{price:.0f} 轨:{band_price:.0f}",
                            xy=(idx, price), xytext=(idx+1.2, price-260),
                            fontsize=8, weight='bold', color='#4b2a86',
                            ha='left', va='top',
                            arrowprops=dict(arrowstyle='-|>', color='#6f42c1', lw=1.4),
                            bbox=dict(boxstyle='round', facecolor='#eadcf8',
                                      edgecolor='#6f42c1', alpha=0.9))

    # 设置上图参数
    ax1.set_xlim(-0.5, len(df)+1.5)
    tick_positions = list(range(0, len(df), 7)) + [len(df)-1]
    ax1.set_xticks(tick_positions)
    tick_labels = [x_dates[i] for i in tick_positions]
    ax1.set_xticklabels(tick_labels, rotation=45, ha='right')
    ax1.set_ylabel('价格 (元/吨)', fontsize=12)
    ax1.set_title(title, fontsize=14, weight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # 图例框（左上角横向排列）
    ax1.legend(loc='upper left', fontsize=8, bbox_to_anchor=(0, 1))

    # 统计框
    if signals:
        outer_count = len(signals.get('outer', []))
        inner_count = len(signals.get('inner', []))
        stats = f"【统计】\n布林外层:{outer_count}个\n布林内层:{inner_count}个"
        ax1.text(0.28, 0.97, stats, transform=ax1.transAxes, fontsize=8,
                 va='top', ha='left', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    # 信号图例框
    legend_text = "【信号图例】\n▲/▼布林外层\n●布林内层\n★明天预测\n底部:红趋势|绿震荡"
    ax1.text(0.52, 0.97, legend_text, transform=ax1.transAxes, fontsize=8,
             va='top', ha='left', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    # ===== 中图：BandWidth对比 + 市场状态 =====
    ax2 = axes[1]

    if 'market_states' in df.columns:
        for i, state in enumerate(df['market_states'].values):
            ax2.axvspan(i-0.5, i+0.5, alpha=0.4,
                        color='red' if state == 'trend' else 'green')

    ax2.plot(x_idx, df['bw_1_8s'].values, 'black', linewidth=2, label='外层BandWidth(1.8σ)')
    ax2.plot(x_idx, df['bw_1_2s'].values, 'gray', linewidth=1.5, linestyle='--', label='内层BandWidth(1.2σ)')
    ax2.axhline(y=6, color='purple', linestyle=':', alpha=0.5, label='Squeeze阈值')
    ax2.set_ylabel('BandWidth (%)', fontsize=12)
    ax2.set_title('双布林带宽度对比 + 市场状态 (红=趋势, 绿=震荡)', fontsize=12, weight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(x_idx[::7])
    ax2.set_xticklabels(x_dates[::7], rotation=45, ha='right')

    # ===== 下图：%B指标对比 =====
    ax3 = axes[2]

    # 外层%B超买超卖区域
    ax3.fill_between(x_idx, df['pct_b_1_8s'].values, 1.0,
                     where=df['pct_b_1_8s'].values > 1.0, alpha=0.3, color='red')
    ax3.fill_between(x_idx, df['pct_b_1_8s'].values, 0.0,
                     where=df['pct_b_1_8s'].values < 0.0, alpha=0.3, color='green')

    ax3.plot(x_idx, df['pct_b_1_8s'].values, 'blue', linewidth=2, label='外层%B(1.8σ)')
    ax3.plot(x_idx, df['pct_b_1_2s'].values, 'cyan', linewidth=1.5, linestyle='--', label='内层%B(1.2σ)')

    # 参考线
    ax3.axhline(y=1.0, color='red', linewidth=1.5, linestyle='-', label='外层上轨')
    ax3.axhline(y=0.0, color='green', linewidth=1.5, linestyle='-', label='外层下轨')
    ax3.axhline(y=0.5, color='orange', linewidth=1, linestyle='-', label='中轨')

    ax3.set_ylabel('%B', fontsize=12)
    ax3.set_xlabel('日期', fontsize=12)
    ax3.set_title('双布林带%B指标对比', fontsize=12, weight='bold')
    ax3.legend(loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(x_idx[::7])
    ax3.set_xticklabels(x_dates[::7], rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f'图表已保存: {output_path}')


def generate_jmf_trailing_chart(df: pd.DataFrame,
                                predictions: Dict,
                                signals: Dict,
                                output_path: str,
                                future_date: str = None,
                                title: str = 'PTA期货价格预测 - JMF ATR拖尾交易系统'):
    """Generate a JMF-only chart for comparing the fitted trailing-band rule."""
    x_dates = [str(d)[:10] for d in df.index]
    x_idx = list(range(len(df)))

    fig, axes = plt.subplots(2, 1, figsize=(20, 11), gridspec_kw={'height_ratios': [3, 1]})
    ax1, ax2 = axes

    if 'jmf_upper' in df.columns and 'jmf_lower' in df.columns:
        ax1.fill_between(
            x_idx,
            df['jmf_lower'].values,
            df['jmf_upper'].values,
            facecolor='#f9c74f',
            edgecolor='#b45f06',
            alpha=0.18,
            hatch='////',
            linewidth=0.0,
            label='JMF ATR拖尾区域',
            zorder=1,
        )
        ax1.plot(x_idx, df['jmf_upper'].values, color='#c96f00', linewidth=3.0,
                 linestyle=(0, (6, 2, 1, 2)), label='JMF上轨', zorder=4)
        ax1.plot(x_idx, df['jmf_lower'].values, color='#6f42c1', linewidth=3.0,
                 linestyle=(0, (6, 2, 1, 2)), label='JMF下轨', zorder=4)

    ax1.plot(x_idx, df['avg'].values, color='#1f77b4', linewidth=2.3, label='真实日均价', zorder=5)

    if predictions and 'dates' in predictions:
        pred_dates = predictions['dates']
        pred_prices = predictions['prices']
        date_lookup = {str(date)[:10]: pos for pos, date in enumerate(df.index)}
        pred_x_idx = []
        pred_prices_in_data = []
        for i, date in enumerate(pred_dates):
            date_key = str(date)[:10]
            if date_key in date_lookup:
                pred_x_idx.append(date_lookup[date_key])
                pred_prices_in_data.append(pred_prices[i])

        if pred_x_idx:
            ax1.plot(pred_x_idx, pred_prices_in_data, color='#d627ff', linewidth=2.3,
                     linestyle='--', label='LSTM预测', zorder=6)

        if len(pred_prices) > len(pred_x_idx):
            future_idx = len(df)
            future_price = pred_prices[-1]
            if pred_x_idx:
                ax1.plot([pred_x_idx[-1], future_idx],
                         [pred_prices_in_data[-1], future_price],
                         color='#d627ff', linewidth=2.0, linestyle='--', alpha=0.7)
            ax1.scatter(future_idx, future_price, color='magenta', s=180, marker='*',
                        zorder=10, edgecolors='black', linewidths=1.2)
            future_label = f'{str(future_date)[:10]}预测\n{future_price:.0f}' if future_date else f'明日预测\n{future_price:.0f}'
            ax1.annotate(future_label, xy=(future_idx, future_price),
                         xytext=(future_idx-2, future_price+220), fontsize=9,
                         weight='bold', color='purple', ha='right', va='bottom',
                         bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.9))

    if signals and 'jmf' in signals:
        for sig in signals['jmf']:
            idx = sig['idx']
            price = sig.get('price')
            band_price = sig.get('band_price', price)
            if idx < 0 or idx >= len(df) or pd.isna(price):
                continue
            if sig['type'] == 'BUY':
                ax1.scatter(idx, price, facecolors='none', edgecolors='#c96f00',
                            s=280, marker='D', linewidths=2.6, zorder=12)
                ax1.annotate(f"JMF买入\n{str(sig['date'])[:10]}\n价:{price:.0f} 轨:{band_price:.0f}",
                             xy=(idx, price), xytext=(idx+1.2, price+260),
                             fontsize=8, weight='bold', color='#9a4d00',
                             ha='left', va='bottom',
                             arrowprops=dict(arrowstyle='-|>', color='#c96f00', lw=1.4),
                             bbox=dict(boxstyle='round', facecolor='#fff2cc',
                                       edgecolor='#c96f00', alpha=0.92))
            else:
                ax1.scatter(idx, price, color='#6f42c1', s=300, marker='X',
                            linewidths=1.5, zorder=12)
                ax1.annotate(f"JMF卖出\n{str(sig['date'])[:10]}\n价:{price:.0f} 轨:{band_price:.0f}",
                             xy=(idx, price), xytext=(idx+1.2, price-260),
                             fontsize=8, weight='bold', color='#4b2a86',
                             ha='left', va='top',
                             arrowprops=dict(arrowstyle='-|>', color='#6f42c1', lw=1.4),
                             bbox=dict(boxstyle='round', facecolor='#eadcf8',
                                       edgecolor='#6f42c1', alpha=0.92))

    ax1.set_xlim(-0.5, len(df)+1.5)
    tick_positions = list(range(0, len(df), 7)) + [len(df)-1]
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([x_dates[i] for i in tick_positions], rotation=45, ha='right')
    ax1.set_ylabel('价格 (元/吨)', fontsize=12)
    ax1.set_title(title, fontsize=14, weight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.legend(loc='upper left', fontsize=8)

    if 'jmf_atr' in df.columns:
        ax2.plot(x_idx, df['jmf_atr'].values, color='#8c564b', linewidth=2, label='JMF ATR')
        ax2.set_ylabel('ATR', fontsize=12)
        ax2.legend(loc='upper left', fontsize=8)
    ax2.set_xlabel('日期', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(x_idx[::7])
    ax2.set_xticklabels(x_dates[::7], rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f'JMF图表已保存: {output_path}')


def generate_signals(df: pd.DataFrame,
                     start_date: str = None,
                     end_date: str = None) -> Tuple[Dict, pd.DataFrame]:
    """
    生成双布林带交易信号

    Args:
        df: 包含布林带数据的DataFrame
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        ({'outer': 外层信号列表, 'inner': 内层信号列表}, 带market_states的df)
    """
    # 复制df避免修改原数据
    df_signals = df.copy()

    if start_date:
        df_signals = df_signals.loc[start_date:]
    if end_date:
        df_signals = df_signals.loc[:end_date]

    # 计算市场状态
    market_states = []
    for i in range(len(df_signals)):
        if i >= 5:
            bw_change_3d = df_signals['bw_change_3d'].iloc[i] if pd.notna(df_signals['bw_change_3d'].iloc[i]) else 0
            change_5d = abs((df_signals['avg'].iloc[i] - df_signals['avg'].iloc[i-5]) / df_signals['avg'].iloc[i-5] * 100)
            is_trend = (bw_change_3d > 30) or (change_5d > 8.0)
            market_states.append('trend' if is_trend else 'oscillation')
        else:
            market_states.append('oscillation')

    df_signals['market_states'] = market_states

    # 外层信号（必须操作）
    outer_signals = []

    for i in range(1, len(df_signals)):
        date = df_signals.index[i]
        curr_price = df_signals['avg'].iloc[i]
        prev_price = df_signals['avg'].iloc[i-1]

        curr_upper = df_signals['upper_1_8s'].iloc[i]
        curr_lower = df_signals['lower_1_8s'].iloc[i]
        curr_mid = df_signals['ma20'].iloc[i]
        prev_mid = df_signals['ma20'].iloc[i-1]
        curr_pct_b = df_signals['pct_b_1_8s'].iloc[i]
        prev_pct_b = df_signals['pct_b_1_8s'].iloc[i-1]
        curr_bw = df_signals['bw_1_8s'].iloc[i]
        prev_bw = df_signals['bw_1_8s'].iloc[i-1]
        ma20_slope_3d = df_signals['ma20_slope_3d'].iloc[i] if pd.notna(df_signals['ma20_slope_3d'].iloc[i]) else 0

        signal_type = None
        signal_reason = None

        # 规则1：上轨回落卖出
        if prev_pct_b > 1.0 and curr_pct_b < 1.0:
            signal_type = 'SELL'
            signal_reason = f'外层上轨回落 (%B: {prev_pct_b:.2f}->{curr_pct_b:.2f})'

        # 规则2：下轨反弹买入 + MA20向上
        if prev_pct_b < 0.0 and curr_pct_b > 0.0:
            if ma20_slope_3d > 0:
                signal_type = 'BUY'
                signal_reason = f'外层下轨反弹 (%B: {prev_pct_b:.2f}->{curr_pct_b:.2f})'

        # 规则3：Squeeze突破买入
        if i >= 20:
            bw_min_20 = df_signals['bw_1_8s'].iloc[i-20:i].min()
            if curr_bw > bw_min_20 * 1.2 and curr_price > curr_upper and curr_bw > prev_bw:
                signal_type = 'BUY'
                signal_reason = f'外层Squeeze突破 (BW: {bw_min_20:.1f}%->{curr_bw:.1f}%)'

        # 规则4：跌破中轨卖出 + MA20向下
        if curr_price < curr_mid and prev_price >= prev_mid and ma20_slope_3d < 0:
            signal_type = 'SELL'
            signal_reason = f'外层跌破中轨 (MA20向下)'

        # 规则5：中轨附近机会
        if 0 < curr_pct_b < 1:
            if 0.3 < curr_pct_b < 0.5 and ma20_slope_3d > 0:
                signal_type = 'BUY'
                signal_reason = f'外层中轨下方买入 (%B: {curr_pct_b:.2f})'
            elif 0.5 < curr_pct_b < 0.7 and ma20_slope_3d < 0:
                signal_type = 'SELL'
                signal_reason = f'外层中轨上方卖出 (%B: {curr_pct_b:.2f})'

        # 信号过滤（间隔≥3天）
        if signal_type:
            recent_same = False
            for sig in outer_signals:
                if sig['type'] == signal_type and (i - sig['idx']) <= 3:
                    recent_same = True
                    break

            if not recent_same:
                market_type = '趋势市' if market_states[i] == 'trend' else '震荡市'
                outer_signals.append({
                    'date': date,
                    'idx': i,
                    'type': signal_type,
                    'reason': signal_reason,
                    'level': '外层',
                    'market': market_type,
                    'price': curr_price,
                    'pct_b': curr_pct_b,
                    'bandwidth': curr_bw
                })

    # 内层信号（可选操作）
    inner_signals = []

    for i in range(1, len(df_signals)):
        date = df_signals.index[i]
        curr_price = df_signals['avg'].iloc[i]

        curr_pct_b_inner = df_signals['pct_b_1_2s'].iloc[i]
        prev_pct_b_inner = df_signals['pct_b_1_2s'].iloc[i-1]
        ma20_slope_3d = df_signals['ma20_slope_3d'].iloc[i] if pd.notna(df_signals['ma20_slope_3d'].iloc[i]) else 0
        curr_pct_b_outer = df_signals['pct_b_1_8s'].iloc[i]

        signal_type = None
        signal_reason = None

        # 内层下轨反弹
        if prev_pct_b_inner < 0.0 and curr_pct_b_inner > 0.0:
            signal_type = 'BUY'
            signal_reason = f'内层下轨反弹 (%B: {prev_pct_b_inner:.2f}->{curr_pct_b_inner:.2f})'

        # 内层上轨回落
        elif prev_pct_b_inner > 1.0 and curr_pct_b_inner < 1.0:
            signal_type = 'SELL'
            signal_reason = f'内层上轨回落 (%B: {prev_pct_b_inner:.2f}->{curr_pct_b_inner:.2f})'

        # 外层区间内的中轨附近机会
        elif 0 < curr_pct_b_outer < 1:
            if 0.3 < curr_pct_b_inner < 0.5 and ma20_slope_3d > 0:
                signal_type = 'BUY'
                signal_reason = f'内层中轨下方买入 (%B: {curr_pct_b_inner:.2f})'
            elif 0.5 < curr_pct_b_inner < 0.7 and ma20_slope_3d < 0:
                signal_type = 'SELL'
                signal_reason = f'内层中轨上方卖出 (%B: {curr_pct_b_inner:.2f})'

        if signal_type:
            market_type = '趋势市' if market_states[i] == 'trend' else '震荡市'
            inner_signals.append({
                'date': date,
                'idx': i,
                'type': signal_type,
                'reason': signal_reason,
                'level': '内层',
                'market': market_type,
                'price': curr_price,
                'pct_b': curr_pct_b_inner,
                'pct_b_outer': curr_pct_b_outer
            })

    return {
        'outer': outer_signals,
        'inner': inner_signals,
        'market_states': market_states
    }, df_signals


if __name__ == '__main__':
    print('可视化模块')
