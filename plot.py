import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib as mpl
import numpy as np
import pandas as pd
import random

# ============================================================
# 0. 解决中文显示问题
# ============================================================
mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS', 'sans-serif']
mpl.rcParams['axes.unicode_minus'] = False

# ============================================================
# 配置参数
# ============================================================
MAX_DISPLAY_POINTS = 800         # 整体图降采样上限
MAX_XTICKS_OVERALL = 20          # 整体图 X 轴刻度数
MAX_XTICKS_WEEK = 14             # 周图 X 轴刻度数
FIGURE_WIDTH = 16
FIGURE_HEIGHT = 10               # 上下两图，高度加大
LINE_WIDTH = 1.0
ROTATE_XLABEL = 30
RANDOM_SEED = None               # 设为固定整数可复现随机结果，None 则每次不同

# ============================================================
# 1. 读取 CSV
# ============================================================
df = pd.read_csv('power_data.csv', encoding='utf-8')
df['数据时间'] = pd.to_datetime(df['数据时间'])
df = df.sort_values('数据时间').reset_index(drop=True)
df = df.rename(columns={'总有功功率（kw）': 'power_kw'})

total_points = len(df)
data_min_date = df['数据时间'].min()
data_max_date = df['数据时间'].max()
print(f"数据总量: {total_points} 条")
print(f"时间范围: {data_min_date} ~ {data_max_date}")

# ============================================================
# 2. 按 ISO 周分组，随机选取一周
# ============================================================
df['iso_year'] = df['数据时间'].dt.isocalendar().year
df['iso_week'] = df['数据时间'].dt.isocalendar().week
df['week_key'] = df['iso_year'].astype(str) + '-W' + df['iso_week'].astype(str).str.zfill(2)

week_keys = df['week_key'].unique()
print(f"共有 {len(week_keys)} 个ISO周")

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)
selected_week = random.choice(week_keys)
print(f"随机选中: ISO {selected_week}")

# 筛选该周数据
df_week = df[df['week_key'] == selected_week].copy()
week_start = df_week['数据时间'].min()
week_end = df_week['数据时间'].max()
week_points = len(df_week)
print(f"该周数据量: {week_points} 条 ({week_start} ~ {week_end})")

# ============================================================
# 3. 整体数据降采样（仅用于绘图，不影响周数据）
# ============================================================
if total_points > MAX_DISPLAY_POINTS:
    step = total_points // MAX_DISPLAY_POINTS
    df_overall = df.iloc[::step].copy()
    print(f"整体图已降采样: {len(df_overall)} 条 (步长={step})")
else:
    df_overall = df

# ============================================================
# 4. 绘图 —— 上下两个子图
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# ===================== 上图：整体趋势 =====================
ax1.plot(df_overall['数据时间'], df_overall['power_kw'],
         linewidth=LINE_WIDTH, alpha=0.8, color='#2c7bb6')

overall_mean = df['power_kw'].mean()
overall_max = df['power_kw'].max()
overall_min = df['power_kw'].min()
years = sorted(set(d.year for d in df_overall['数据时间']))
year_str = f'{years[0]}年' if len(years) == 1 else f'{years[0]}-{years[-1]}年'

ax1.axhline(y=overall_mean, color='r', linestyle=':', alpha=0.7,
            label=f'均值: {overall_mean:.2f} kw')
ax1.legend(fontsize=9, loc='upper right')
ax1.grid(True, linestyle='--', alpha=0.3)
ax1.set_xlabel('时间', fontsize=11)
ax1.set_ylabel('功率（kw）', fontsize=11)
ax1.set_title(f'① 整体趋势  {year_str}  （共{total_points}条，显示{len(df_overall)}条）',
              fontsize=13, fontweight='bold')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=MAX_XTICKS_OVERALL))
plt.setp(ax1.get_xticklabels(), rotation=ROTATE_XLABEL, ha='right', fontsize=8)

# 用浅色背景标注选中周的位置
ax1.axvspan(week_start, week_end, color='orange', alpha=0.12, label=f'选中: {selected_week}')
ax1.legend(fontsize=9, loc='upper right')

# ===================== 下图：选中周详情 =====================
ax2.plot(df_week['数据时间'], df_week['power_kw'],
         marker='.', markersize=2, linewidth=LINE_WIDTH + 0.2,
         alpha=0.85, color='#d7191c')

week_mean = df_week['power_kw'].mean()
week_max = df_week['power_kw'].max()
week_min = df_week['power_kw'].min()
ax2.axhline(y=week_mean, color='r', linestyle=':', alpha=0.7,
            label=f'均值: {week_mean:.2f} kw')
ax2.axhline(y=week_max, color='orange', linestyle='--', alpha=0.4,
            label=f'峰值: {week_max:.2f} kw')
ax2.axhline(y=week_min, color='green', linestyle='--', alpha=0.4,
            label=f'谷值: {week_min:.2f} kw')
ax2.legend(fontsize=9, loc='upper right')

ax2.grid(True, linestyle='--', alpha=0.3)
ax2.set_xlabel('时间', fontsize=11)
ax2.set_ylabel('功率（kw）', fontsize=11)
ax2.set_title(f'② ISO {selected_week}  （{week_start.date()} ~ {week_end.date()}）  [共{week_points}个点]',
              fontsize=13, fontweight='bold')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
ax2.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=MAX_XTICKS_WEEK))
plt.setp(ax2.get_xticklabels(), rotation=ROTATE_XLABEL, ha='right', fontsize=8)

# ============================================================
# 5. 收尾
# ============================================================
plt.tight_layout()
plt.show()
