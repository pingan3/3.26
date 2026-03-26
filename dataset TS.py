import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import os
import re
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.signal import medfilt

class TSDataProcessor:
    def __init__(self, data_path, window_size=50, smooth_kernel=7, threshold=0.03):
        self.data_path = data_path
        self.window_size = window_size
        self.smooth_kernel = smooth_kernel
        self.threshold = threshold
        self.battery_groups = {}  # 存储结构: {bid: [{'cycle': idx, 'capacity': val, 'vit': [v,i,t]}, ...]}

    def _get_battery_info(self, filename):
        """解析文件名，例如从 '4HRCYC04_charge_1.csv' 提取 ID 和序号"""
        name = os.path.splitext(filename)[0]
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0], int(parts[1])
        return name, 0

    def _clean_and_smooth(self, caps):
        """修复容量跳变点并进行中值滤波"""
        cleaned = caps.copy()
        # 1. 简单离群点修复：如果某点比前后点的均值低出阈值，则修复它
        for i in range(1, len(cleaned) - 1):
            expected = (cleaned[i-1] + cleaned[i+1]) / 2
            if (expected - cleaned[i]) > self.threshold:
                cleaned[i] = expected
        # 2. 中值滤波去毛刺
        if len(cleaned) > self.smooth_kernel:
            cleaned = medfilt(cleaned, kernel_size=self.smooth_kernel)
        return cleaned

    def process_data(self):
        """核心处理逻辑：读取 -> 提取 -> 聚合"""
        if not os.path.exists(self.data_path):
            print(f"错误：路径不存在 {self.data_path}")
            return

        files = [f for f in os.listdir(self.data_path) if f.endswith('.csv')]
        # 预排序：按文件名中的数字逻辑排序
        files.sort(key=lambda x: [int(s) for s in re.findall(r'\d+', x)])

        print(f"正在处理 TS 数据集，共 {len(files)} 个文件...")
        for f in tqdm(files):
            bid, cycle_idx = self._get_battery_info(f)
            if bid not in self.battery_groups:
                self.battery_groups[bid] = []

            try:
                df = pd.read_csv(os.path.join(self.data_path, f))
                # 提取容量：兼容不同列名
                if 'capacity' in df.columns:
                    cap = df['capacity'].max()
                elif 'quantity' in df.columns:
                    cap = df['quantity'].max()
                else:
                    continue
                
                # 提取物理特征路 (电压, 电流, 温度) 的均值
                if not {'volt', 'current', 'temp'}.issubset(df.columns):
                    continue
                vit = [df['volt'].mean(), df['current'].mean(), df['temp'].mean()]
                
                self.battery_groups[bid].append({
                    'cycle': cycle_idx, 
                    'capacity': cap, 
                    'vit': vit
                })
            except Exception as e:
                continue

        # 排序与平滑处理
        for bid in self.battery_groups:
            self.battery_groups[bid].sort(key=lambda x: x['cycle'])
            caps = np.array([d['capacity'] for d in self.battery_groups[bid]])
            if len(caps) > 0:
                smoothed_caps = self._clean_and_smooth(caps)
                for i, s_cap in enumerate(smoothed_caps):
                    self.battery_groups[bid][i]['capacity'] = s_cap

    def plot_curves(self):
        """绘制容量退化曲线"""
        plt.figure(figsize=(12, 6),dpi=100)
        sorted_bids = sorted(self.battery_groups.keys())
        
        for bid in sorted_bids:
            data = self.battery_groups[bid]
            if not data: continue
            cycles = [d['cycle'] for d in data]
            caps = [d['capacity'] for d in data]
            plt.plot(cycles, caps, label=bid, lw=1.2)

        plt.title("TS Capacity Degradation Curves", fontsize=14)
        plt.xlabel("Cycle Number", fontsize=12)
        plt.ylabel("Capacity (Ah)", fontsize=12)
        # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='x-small', ncol=2)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.xlim(xmin=0)
        plt.show()

    def save_to_pt(self, output_file):
        """生成并保存为双路输入的 .pt 文件"""
        final_tasks = []
        for bid, group in self.battery_groups.items():
            if len(group) < self.window_size + 1: continue
            
            caps = np.array([[g['capacity']] for g in group])
            vits = np.array([g['vit'] for g in group])
            
            # 物理特征归一化 (针对 1600+ 的大电流数值进行压缩)
            v_min, v_max = vits.min(axis=0), vits.max(axis=0)
            vits_norm = (vits - v_min) / (v_max - v_min + 1e-6)
            
            task_samples = []
            for i in range(len(group) - self.window_size):
                task_samples.append({
                    'path1': torch.FloatTensor(caps[i : i + self.window_size]),      # 容量序列路
                    'path2': torch.FloatTensor(vits_norm[i : i + self.window_size]), # 物理背景路
                    # 'path2': torch.FloatTensor(vits[i : i + self.window_size]), # 物理背景路
                    'label': torch.FloatTensor([caps[i + self.window_size]])        # 预测目标
                })
            final_tasks.append(task_samples)
        
        torch.save(final_tasks, output_file)
        print(f"数据已成功保存至 {output_file}，包含 {len(final_tasks)} 个电池任务。")

# --- 脚本执行入口 ---
if __name__ == "__main__":
    # 设定 TS 数据集路径
    TS_PATH = r"d:\qpa\SOH-estimation-by-mata-learning-main 1\Tshall 3"
    
    # 1. 初始化处理器
    processor = TSDataProcessor(TS_PATH, window_size=50)
    
    # 2. 处理数据
    processor.process_data()
    
    # 3. 绘制退化曲线（用于检查清洗效果）
    processor.plot_curves()
    
    # 4. 保存为 .pt 文件
    processor.save_to_pt("processed_TS_data_1.pt")