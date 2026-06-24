import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# --- 必须用 tf.keras，与训练时一致 ---
import tensorflow as tf
from tensorflow.keras.models import load_model

# ============================================================
# 0. 中文支持
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 加载数据 & 划分测试集
# ============================================================
dataset = pd.read_csv('power_data.csv', encoding='utf-8', index_col=[0])
dataset = np.array(dataset)

a = []
for item in dataset:
    a.append(item[0])

dataset = pd.DataFrame(a)
n = len(a)

# 测试集：最后 10%
test = dataset.iloc[int(n * 0.9): int(n), [0]]

# ============================================================
# 2. 归一化（用测试集自身 fit，独立评估）
# ============================================================
scaler = MinMaxScaler(feature_range=(0, 1))
test_scaled = scaler.fit_transform(test)

# ============================================================
# 3. 构造时间序列样本（窗口 = 96）
# ============================================================
x_test = []
y_test = []
for i in range(96, len(test_scaled)):
    x_test.append(test_scaled[i - 96:i, :])   # (96, 1)
    y_test.append(test_scaled[i, :])           # (1,)

# 关键：np.array 后自动变为 (n_samples, 96, 1) 和 (n_samples, 1)
x_test = np.array(x_test)
y_test = np.array(y_test)

print(f"x_test shape: {x_test.shape}")   # 应为 (N, 96, 1) — 3D ✓
print(f"y_test shape: {y_test.shape}")   # 应为 (N, 1)

# ============================================================
# 4. 加载模型 & 预测
# ============================================================
model = load_model('lstm_model')
print("模型已加载，开始预测...")

predicted = model.predict(x_test)
print(f"预测结果 shape: {predicted.shape}")

# ============================================================
# 5. 反归一化（还原为真实功率值）
# ============================================================
predicted_real = scaler.inverse_transform(predicted)
y_test_real = scaler.inverse_transform(y_test)

# ============================================================
# 6. 绘制预测 vs 实际
# ============================================================
plt.figure(figsize=(14, 6))
plt.plot(y_test_real, label='实际值', alpha=0.7)
plt.plot(predicted_real, label='预测值', alpha=0.7)
plt.title(f'LSTM 功率预测 vs 实际值  (测试集, 共{len(y_test_real)}个点)')
plt.xlabel('样本序号')
plt.ylabel('功率（kw）')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()
