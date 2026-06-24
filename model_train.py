import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# --- 用 tf.keras（TensorFlow 自带），避免老版 keras 2.4.3 与 TF 2.6 的兼容问题 ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ============================================================
# 0. 解决中文显示问题
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 加载数据
# ============================================================
dataset = pd.read_csv('power_data.csv', encoding='utf-8', index_col=[0])

dataset = np.array(dataset)

a = []
for item in dataset:
    a.append(item[0])

dataset = pd.DataFrame(a)

# 80% 训练 / 10% 验证 / 10% 测试
n = len(a)
train = dataset.iloc[0: int(n * 0.8), [0]]
val   = dataset.iloc[int(n * 0.8): int(n * 0.9), [0]]
test  = dataset.iloc[int(n * 0.9): int(n), [0]]

# ============================================================
# 2. 数据归一化
# ============================================================
scaler = MinMaxScaler(feature_range=(0, 1))
train = scaler.fit_transform(train)
val   = scaler.transform(val)          # 注意：验证集用 transform，不用 fit_transform

# ============================================================
# 3. 构造时间序列样本（窗口 = 96）
# ============================================================
def create_sequences(data, window=96):
    X, y = [], []
    for i in np.arange(window, len(data)):
        X.append(data[i - window:i, :])
        y.append(data[i, :])
    return np.array(X), np.array(y)

x_train, y_train = create_sequences(train, 96)
x_val,   y_val   = create_sequences(val,   96)

print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
print(f"x_val:   {x_val.shape},   y_val:   {y_val.shape}")

# ============================================================
# 4. 构建模型
# ============================================================
model = Sequential(name='LSTM_power_predictor')
model.add(LSTM(10, return_sequences=True, activation='relu', input_shape=(96, 1)))
model.add(LSTM(15, return_sequences=False, activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(1))

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
model.summary()

# ============================================================
# 5. 训练
# ============================================================
history = model.fit(
    x_train, y_train,
    batch_size=512,
    epochs=30,
    validation_data=(x_val, y_val),
    verbose=1
)

# ============================================================
# 6. 保存模型（SavedModel 格式，不依赖 h5py）
# ============================================================
model.save('lstm_model')
print("模型已保存到 ./lstm_model/ 目录")

# ============================================================
# 7. 绘制损失曲线
# ============================================================
plt.figure(figsize=(12, 8))
plt.plot(history.history['loss'], label='训练集损失')
plt.plot(history.history['val_loss'], label='验证集损失')
plt.title('训练集和验证集损失')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
