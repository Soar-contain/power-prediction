import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import numpy as np

# ============================================================
# 中文支持（显式注册字体，解决方框问题）
# ============================================================
_font_path = r'C:\Windows\Fonts\simhei.ttf'
fm.fontManager.addfont(_font_path)
_font_prop = fm.FontProperties(fname=_font_path)
_font_name = _font_prop.get_name()  # 获取字体内部名称
plt.rcParams['font.sans-serif'] = [_font_name, 'Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 重建字体缓存确保生效
fm._load_fontmanager(try_read_cache=False)

fig, ax = plt.subplots(1, 1, figsize=(18, 10))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis('off')

# --- 颜色 ---
COLOR_INPUT   = '#a6cee3'
COLOR_LSTM    = '#1f78b4'
COLOR_DENSE   = '#33a02c'
COLOR_OUTPUT  = '#fb9a99'
COLOR_BG      = '#f7f7f7'
COLOR_ARROW   = '#555555'
COLOR_TEXT    = '#333333'
COLOR_SHAPE   = '#b2df8a'  # 形状信息

def draw_layer(ax, x, y, w, h, label_top, label_bottom, color, fontsize=9):
    """绘制一个层块"""
    rect = mpatches.FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.15", ec='white', fc=color, lw=1.5, alpha=0.9
    )
    ax.add_patch(rect)
    ax.text(x, y + h/2 + 0.3, label_top, ha='center', va='bottom',
            fontsize=fontsize, fontweight='bold', color=COLOR_TEXT)
    ax.text(x, y, label_bottom, ha='center', va='center',
            fontsize=fontsize - 1, color='white', fontweight='bold')

def draw_arrow(ax, x1, y1, x2, y2):
    """绘制连接箭头"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=COLOR_ARROW,
                               lw=2.5, connectionstyle='arc3,rad=0'))

def draw_conn_line(ax, x_start, y_start, x_end, y_end, label=''):
    """绘制横向连接线（用于 LSTM 展开示意）"""
    ax.plot([x_start, x_end], [y_start, y_end], color='#999999', lw=0.8, alpha=0.5)
    if label:
        ax.text((x_start + x_end) / 2, y_start + 0.15, label, ha='center', va='bottom',
                fontsize=6, color='#888888')

# ============================================================
# 标题
# ============================================================
ax.text(10, 13.5, 'LSTM 功率预测 · 网络结构图',
        ha='center', va='center', fontsize=18, fontweight='bold', color=COLOR_TEXT)

# ============================================================
# 各层位置：x 从左到右均匀分布
# ============================================================
layers = [
    # (x_center, 宽度, 高度, 顶部标签, 内部文本, 颜色)
    (2.5,  2.2, 1.8, '输入层', 'Input (96, 1)\n96个时间步\n1个特征', COLOR_INPUT),
    (6.5,  2.2, 2.4, 'LSTM 层 1', 'LSTM(10)\nreturn_sequences=True\n激活: ReLU\n输出: (96, 10)', COLOR_LSTM),
    (10.5, 2.2, 2.4, 'LSTM 层 2', 'LSTM(15)\nreturn_sequences=False\n激活: ReLU\n输出: (15,)', COLOR_LSTM),
    (14.0, 1.8, 1.8, '全连接层 1', 'Dense(10)\n激活: ReLU\n输出: (10,)', COLOR_DENSE),
    (17.5, 1.6, 1.8, '输出层', 'Dense(1)\n输出: (1,)\n预测功率 (kw)', COLOR_OUTPUT),
]

for x, w, h, top, inside, color in layers:
    draw_layer(ax, x, 9.5, w, h, top, inside, color, fontsize=8)

# ============================================================
# 箭头连接各层
# ============================================================
layer_xs = [2.5, 6.5, 10.5, 14.0, 17.5]
for i in range(len(layer_xs) - 1):
    x1 = layer_xs[i] + 1.0
    x2 = layer_xs[i+1] - 1.0
    y_mid = 9.5
    draw_arrow(ax, x1, y_mid, x2, y_mid)

# ============================================================
# LSTM 层 1 展开示意（下方）— 展示时间步展开
# ============================================================
ax.text(6.5, 7.8, '◤ 时间步展开示意 (Unrolled)', ha='center', va='center',
        fontsize=9, fontweight='bold', color='#1f78b4')

# 画 LSTM cell 的展开小框
cell_y = 6.0
n_cells = 8
cell_w = 1.0
cell_h = 0.8
cell_gap = 0.2
total_w = n_cells * cell_w + (n_cells - 1) * cell_gap
start_x = 6.5 - total_w / 2 + cell_w / 2

for i in range(n_cells):
    cx = start_x + i * (cell_w + cell_gap)
    c = mpatches.FancyBboxPatch(
        (cx - cell_w/2, cell_y - cell_h/2), cell_w, cell_h,
        boxstyle="round,pad=0.06", ec='#1f78b4', fc=COLOR_LSTM, lw=1.2, alpha=0.85
    )
    ax.add_patch(c)
    ax.text(cx, cell_y, f'$h_{{{i+1}}}$', ha='center', va='center',
            fontsize=7, color='white', fontweight='bold')

# 时间步箭头
for i in range(n_cells - 1):
    ax.annotate('', xy=(start_x + (i+1)*(cell_w+cell_gap) - cell_w/2 - cell_gap + 0.02, cell_y),
                xytext=(start_x + i*(cell_w+cell_gap) + cell_w/2 + cell_gap - 0.02, cell_y),
                arrowprops=dict(arrowstyle='->', color='white', lw=1.2))

# 输入标注
ax.text(start_x - 0.8, cell_y, '$x_{1}$', ha='center', va='center', fontsize=8, color=COLOR_TEXT)
ax.annotate('', xy=(start_x - cell_w/2, cell_y), xytext=(start_x - 0.5, cell_y),
            arrowprops=dict(arrowstyle='->', color=COLOR_ARROW, lw=1.2))
ax.text(6.5, cell_y - 1.0, '每个时间步输出一个隐藏状态 → (96, 10)',
        ha='center', va='center', fontsize=8, color='#666666')

# ============================================================
# 图例
# ============================================================
legend_elements = [
    mpatches.Patch(fc=COLOR_INPUT,  ec='white', label='输入层'),
    mpatches.Patch(fc=COLOR_LSTM,   ec='white', label='LSTM 层'),
    mpatches.Patch(fc=COLOR_DENSE,  ec='white', label='全连接层 (Dense)'),
    mpatches.Patch(fc=COLOR_OUTPUT, ec='white', label='输出层'),
]
ax.legend(handles=legend_elements, loc='lower center', ncol=4,
          fontsize=9, framealpha=0.8, bbox_to_anchor=(0.5, -0.02))

# ============================================================
# 左下角：参数量信息
# ============================================================
param_text = (
    "⚙  可训练参数估算\n"
    "━━━━━━━━━━━━━━━━━━\n"
    "LSTM(10):   (4 × 10 × (1+10+1)) ≈ 480\n"
    "LSTM(15):   (4 × 15 × (10+15+1)) ≈ 1,560\n"
    "Dense(10):  (15 × 10) + 10 = 160\n"
    "Dense(1):   (10 × 1) + 1 = 11\n"
    "━━━━━━━━━━━━━━━━━━\n"
    "总参数 ≈ 2,211"
)
ax.text(0.3, 3.0, param_text, ha='left', va='top', fontsize=8,
        family='monospace', color=COLOR_TEXT,
        bbox=dict(boxstyle='round,pad=0.5', fc=COLOR_BG, ec='#cccccc', alpha=0.9))

# ============================================================
# 右下角：数据流
# ============================================================
flow_text = (
    "📐  数据流维度变化\n"
    "━━━━━━━━━━━━━━━━━━━━━━\n"
    "输入        (96, 1)\n"
    "     ↓\n"
    "LSTM₁       (96, 10)   ← 每个时间步输出\n"
    "     ↓\n"
    "LSTM₂       (15,)       ← 仅最后一步\n"
    "     ↓\n"
    "Dense₁      (10,)\n"
    "     ↓\n"
    "Dense₂      (1,)        ← 预测值"
)
ax.text(19.7, 3.0, flow_text, ha='right', va='top', fontsize=8,
        family='monospace', color=COLOR_TEXT,
        bbox=dict(boxstyle='round,pad=0.5', fc=COLOR_BG, ec='#cccccc', alpha=0.9))

plt.tight_layout()
plt.show()
