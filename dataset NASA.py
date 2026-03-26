# import os
# import numpy as np
# import torch
# import scipy.io
# from datetime import datetime

# WINDOW_SIZE = 50

# # ------------------- 原始解析函数（保持不变） -------------------

# def convert_to_time(hmm):
#     year, month, day, hour, minute, second = int(hmm[0]), int(hmm[1]), int(hmm[2]), int(hmm[3]), int(hmm[4]), int(hmm[5])
#     return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)

# def loadMat(matfile):

#     data = scipy.io.loadmat(matfile)

#     filename = os.path.splitext(os.path.basename(matfile))[0]

#     print("Detected key:", filename)

#     col = data[filename]
#     col = col[0][0][0][0]

#     size = col.shape[0]
#     data_list = []

#     for i in range(size):
#         k = list(col[i][3][0].dtype.fields.keys())
#         d1, d2 = {}, {}

#         if str(col[i][0][0]) != 'impedance':
#             for j in range(len(k)):
#                 t = col[i][3][0][0][j][0]
#                 l = [t[m] for m in range(len(t))]
#                 d2[k[j]] = l

#         d1['type'] = str(col[i][0][0])
#         d1['temp'] = int(col[i][1][0])
#         d1['time'] = str(convert_to_time(col[i][2][0]))
#         d1['data'] = d2

#         data_list.append(d1)

#     return data_list


# # ------------------- Dual-GRU 专用提取 -------------------

# def extract_dualgru_samples(mat_path):

#     Battery = loadMat(mat_path)

#     capacity_list = []
#     feature_list = []

#     for Bat in Battery:
#         if Bat['type'] == 'discharge':

#             cap = Bat['data']['Capacity'][0]

#             voltage = np.array(Bat['data']['Voltage_measured'])
#             current = np.array(Bat['data']['Current_measured'])
#             temp = np.array(Bat['data']['Temperature_measured'])

#             capacity_list.append(cap)

#             # 第二路统计特征
#             features = [
#                 np.mean(voltage),
#                 np.mean(current),
#                 np.mean(temp),
#             ]

#             feature_list.append(features)

#     capacity = np.array(capacity_list)
#     features = np.array(feature_list)

#     # ---------------- 使用全部生命周期 ----------------
#     eol_index = len(capacity) - 1
#     rul = eol_index - np.arange(len(capacity))

#     if eol_index > 0:
#         rul = rul / eol_index   # 推荐归一化

#     # ---------------- 滑窗 ----------------
#     samples = []

#     for i in range(len(capacity) - WINDOW_SIZE):
#         path1 = capacity[i:i+WINDOW_SIZE].reshape(-1, 1)
#         path2 = features[i:i+WINDOW_SIZE]
#         label = rul[i + WINDOW_SIZE - 1]

#         samples.append({
#             "path1": torch.tensor(path1, dtype=torch.float32),
#             "path2": torch.tensor(path2, dtype=torch.float32),
#             "rul": torch.tensor([label], dtype=torch.float32)
#         })

#     return samples


# # ------------------- 处理全部电池 -------------------

# def process_all(data_dir, battery_list):

#     all_batteries = []

#     for name in battery_list:
#         print("Processing", name)
#         path = os.path.join(data_dir, name + ".mat")

#         battery_samples = extract_dualgru_samples(path)
#         all_batteries.append(battery_samples)

#         print("  Samples:", len(battery_samples))

#     torch.save(all_batteries, "processed_NASA.pt")
#     print("Saved processed_NASA.pt")


# if __name__ == "__main__":

#     battery_list = ['B0005', 'B0006', 'B0007', 'B0018']
#     data_dir = r"/qpa/SOH-estimation-by-mata-learning-main 1/NASA"

#     process_all(data_dir, battery_list)


import os
import numpy as np
import torch
import scipy.io
from datetime import datetime
from scipy.signal import medfilt  # 新增：用于去噪

WINDOW_SIZE = 50

# ------------------- 原始解析函数 -------------------

def convert_to_time(hmm):
    year, month, day, hour, minute, second = int(hmm[0]), int(hmm[1]), int(hmm[2]), int(hmm[3]), int(hmm[4]), int(hmm[5])
    return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)

def loadMat(matfile):
    data = scipy.io.loadmat(matfile)
    filename = os.path.splitext(os.path.basename(matfile))[0]
    print(f"Loading: {filename}")
    col = data[filename]
    col = col[0][0][0][0]
    size = col.shape[0]
    data_list = []
    for i in range(size):
        k = list(col[i][3][0].dtype.fields.keys())
        d1, d2 = {}, {}
        if str(col[i][0][0]) != 'impedance':
            for j in range(len(k)):
                t = col[i][3][0][0][j][0]
                l = [t[m] for m in range(len(t))]
                d2[k[j]] = l
        d1['type'] = str(col[i][0][0])
        d1['temp'] = int(col[i][1][0])
        d1['time'] = str(convert_to_time(col[i][2][0]))
        d1['data'] = d2
        data_list.append(d1)
    return data_list

# ------------------- 数据清洗函数 -------------------

def clean_and_smooth_capacity(caps, threshold=0.05, kernel_size=5):
    """修复跳变点并进行中值滤波（参考 TS 处理逻辑）"""
    cleaned = caps.copy()
    # 离群点简单修复
    for i in range(1, len(cleaned) - 1):
        expected = (cleaned[i-1] + cleaned[i+1]) / 2
        if (expected - cleaned[i]) > threshold:
            cleaned[i] = expected
    # 中值滤波
    if len(cleaned) > kernel_size:
        cleaned = medfilt(cleaned, kernel_size=kernel_size)
    return cleaned

# ------------------- 修改后的提取函数 -------------------

def extract_dualgru_samples(mat_path):
    Battery = loadMat(mat_path)
    capacity_list = []
    feature_list = []

    for Bat in Battery:
        if Bat['type'] == 'discharge':
            # 提取容量
            cap = Bat['data']['Capacity'][0]
            # 提取 V, I, T 均值
            v = np.mean(Bat['data']['Voltage_measured'])
            i = np.mean(Bat['data']['Current_measured'])
            t = np.mean(Bat['data']['Temperature_measured'])
            
            capacity_list.append(cap)
            feature_list.append([v, i, t])

    # 1. 转换为 Numpy 数组
    capacity = np.array(capacity_list)
    features = np.array(feature_list)

    # 2. 数据清洗与平滑（关键改进）
    capacity = clean_and_smooth_capacity(capacity)

    # 3. 物理特征归一化 (Min-Max)
    f_min = features.min(axis=0)
    f_max = features.max(axis=0)
    features_norm = (features - f_min) / (f_max - f_min + 1e-6)

    # 4. 构建滑窗样本 (目标改为 SOH/Capacity)
    samples = []
    # 注意：为了预测下一个点的容量，循环范围减少 1
    for i in range(len(capacity) - WINDOW_SIZE):
        path1 = capacity[i : i + WINDOW_SIZE].reshape(-1, 1)  # 历史容量序列
        path2 = features_norm[i : i + WINDOW_SIZE]           # 物理环境序列
        label = capacity[i + WINDOW_SIZE]                     # 目标：第 T+1 时刻的容量值

        samples.append({
            "path1": torch.tensor(path1, dtype=torch.float32),
            "path2": torch.tensor(path2, dtype=torch.float32),
            "label": torch.tensor([label], dtype=torch.float32) # 统一键名为 label
        })

    return samples

# ------------------- 处理全部电池 -------------------

def process_all(data_dir, battery_list):
    all_tasks = []
    for name in battery_list:
        path = os.path.join(data_dir, name + ".mat")
        if not os.path.exists(path):
            print(f"Warning: {path} not found.")
            continue
            
        battery_samples = extract_dualgru_samples(path)
        if len(battery_samples) > 0:
            all_tasks.append(battery_samples)
            print(f"  Processed {name}: {len(battery_samples)} samples")

    # 保存格式需与 evaluate_on_ts 兼容
    torch.save(all_tasks, "processed_NASA.pt")
    print("\n[Success] processed_NASA.pt has been saved.")

if __name__ == "__main__":
    # 请确保路径正确
    DATA_DIR = r"d:\qpa\SOH-estimation-by-mata-learning-main 1\NASA"
    BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']

    process_all(DATA_DIR, BATTERIES)