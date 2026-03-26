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

class MultiDatasetProcessor:
    def __init__(self, paths_dict, window_size=50, smooth_kernel=7, threshold=0.03):
        self.paths_dict = paths_dict
        self.window_size = window_size
        self.smooth_kernel = smooth_kernel
        self.threshold = threshold
        self.all_results = {} 

    def _extract_numbers(self, text):
        """提取所有数字，用于辅助排序"""
        return [int(s) for s in re.findall(r'\d+', text)]

    def _get_battery_info(self, filename):
        """
        解析复杂文件名，如 'CY25-1_1-#1_2.csv'
        返回: battery_id = 'CY25-1_1-#1', cycle_idx = 2
        """
        name = os.path.splitext(filename)[0]
        # 通常最后一个下划线后面是循环序号
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            battery_id = parts[0]
            cycle_idx = int(parts[1])
        else:
            # 如果不符合上述规则，尝试提取文件名中最后一个数字
            nums = self._extract_numbers(name)
            cycle_idx = nums[-1] if nums else 0
            battery_id = name.replace(f"_{cycle_idx}", "")
        return battery_id, cycle_idx

    def _clean_and_smooth(self, caps):
        """深度修复容量序列"""
        cleaned = caps.copy()
        for i in range(1, len(cleaned) - 1):
            expected = (cleaned[i-1] + cleaned[i+1]) / 2
            if (expected - cleaned[i]) > self.threshold:
                cleaned[i] = expected
        if len(cleaned) > self.smooth_kernel:
            cleaned = medfilt(cleaned, kernel_size=self.smooth_kernel)
        return cleaned

    def process_all(self):
        for b_type, path in self.paths_dict.items():
            print(f"\n--- 正在处理类型: {b_type} ---")
            if not os.path.exists(path):
                print(f"路径不存在: {path}")
                continue
            
            files = [f for f in os.listdir(path) if f.endswith('.csv')]
            # 预排序
            files.sort(key=lambda x: self._extract_numbers(x))
            
            battery_groups = {}
            for f in tqdm(files):
                bid, cycle_idx = self._get_battery_info(f)
                
                if bid not in battery_groups:
                    # 提取电池编号中的数字用于绘图排序
                    nums = self._extract_numbers(bid)
                    b_num = nums[0] if nums else 0
                    battery_groups[bid] = {'num': b_num, 'data': []}
                
                try:
                    df = pd.read_csv(os.path.join(path, f))
                    # 优先取 quantity 列作为容量指标
                    if 'quantity' in df.columns:
                        cap = df['quantity'].max()
                    elif 'capacity' in df.columns:
                        cap = df['capacity'].max()
                    else:
                        continue
                    if cap <= 0: continue
                    
                    # 提取物理特征路 (电压, 电流, 温度)
                    if not {'volt', 'current', 'temp'}.issubset(df.columns):
                        continue
                    vit = [df['volt'].mean(), df['current'].mean(), df['temp'].mean()]
                    
                    battery_groups[bid]['data'].append({
                        'cycle': cycle_idx, 'capacity': cap, 'vit': vit
                    })
                except: continue

            # 对每个电池内部进行循环排序和去噪
            for bid in battery_groups:
                battery_groups[bid]['data'].sort(key=lambda x: x['cycle'])
                caps = np.array([d['capacity'] for d in battery_groups[bid]['data']])
                if len(caps) > 0:
                    smoothed = self._clean_and_smooth(caps)
                    for i, s_cap in enumerate(smoothed):
                        battery_groups[bid]['data'][i]['capacity'] = s_cap
            
            self.all_results[b_type] = battery_groups

    def plot_and_save(self, save_dir):
        if not os.path.exists(save_dir): os.makedirs(save_dir)
        
        for b_type, batteries in self.all_results.items():
            # 1. 绘图 (验证曲线是否顺滑且按电池ID排序)
            plt.figure(figsize=(12, 6),dpi=100)
            sorted_bids = sorted(batteries.keys(), key=lambda x: batteries[x]['num'])
            
            for bid in sorted_bids:
                data = batteries[bid]['data']
                if not data: continue
                plt.plot([d['cycle'] for d in data], [d['capacity'] for d in data], label=bid, lw=1.2)
            
            plt.title(f'Capacity Degradation Curves - {b_type} (Parsed Names)')
            plt.xlabel('Cycle')
            plt.ylabel('Capacity (Ah)')
            # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='xx-small', ncol=2)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.xlim(xmin=0)
            plt.show()

            # 2. 生成双路 .pt 文件
            final_tasks = []
            for bid in sorted_bids:
                group = batteries[bid]['data']
                if len(group) < self.window_size + 1: continue
                
                caps = np.array([g['capacity'] for g in group]).reshape(-1, 1)/1000
                vits = np.array([g['vit'] for g in group])
                
                # 物理特征 Min-Max 归一化
                v_min, v_max = vits.min(axis=0), vits.max(axis=0)
                vits_norm = (vits - v_min) / (v_max - v_min + 1e-6)
                
                task_samples = []
                for i in range(len(group) - self.window_size):
                    task_samples.append({
                        'path1': torch.FloatTensor(caps[i : i + self.window_size]), # 容量路
                        'path2': torch.FloatTensor(vits_norm[i : i + self.window_size]), # 物理路
                        # 'path2': torch.FloatTensor(vits[i : i + self.window_size]), # 物理路
                        'label': torch.FloatTensor([caps[i + self.window_size]]) # 标签
                    })
                final_tasks.append(task_samples)
            
            torch.save(final_tasks, os.path.join(save_dir, f'processed_{b_type}_data_2.pt'))
            print(f">>> {b_type} 处理完成，生成 Task 数量: {len(final_tasks)}")

# --- 配置与运行 ---
paths = {
    "NCA": "/qpa/SOH-estimation-by-mata-learning-main 1/Dataset_1_NCA_battery 3/Dataset_1_50slide",
    "NCM": "/qpa/SOH-estimation-by-mata-learning-main 1/Dataset_2_NCM_battery 3/Dataset_2_50slide",
    "NCM_NCA": "/qpa/SOH-estimation-by-mata-learning-main 1/Dataset_3_NCM_NCA_battery 3/Dataset_3_50slide"
}

if __name__ == "__main__":
    processor = MultiDatasetProcessor(paths, window_size=50)
    processor.process_all()
    processor.plot_and_save('./processed_meta_dataset_1')