
# #原始数据曲线
# import os
# import re
# import numpy as np
# import pandas as pd
# import torch
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# from collections import OrderedDict

# class NEDataManager:
#     def __init__(self, data_path, window_size=30):
#         self.data_path = data_path
#         self.window_size = window_size
#         self.battery_groups = {} 

#     def _extract_numbers(self, text):
#         """使用正则表达式提取文件名中的所有数字，用于精确排序"""
#         return [int(s) for s in re.findall(r'\d+', text)]

#     def _get_exp_id(self, filename):
#         """解析电池ID，例如 'NatureEnergy10_charge_826.csv' -> 'NatureEnergy10'"""
#         # 寻找 _charge_ 之前的部分作为电池标识符
#         match = re.match(r'(.*)_charge', filename)
#         if match:
#             return match.group(1)
#         return "Unknown"

#     def process_and_group(self):
#         """聚合并排序"""
#         files = [f for f in os.listdir(self.data_path) if f.endswith('.csv')]
        
#         # 核心修复：对所有文件名进行数值排序，解决 1, 10, 2 的乱序问题
#         files.sort(key=lambda x: self._extract_numbers(x))
        
#         print(f"正在读取并聚合 {len(files)} 个文件...")

#         for f in tqdm(files):
#             exp_id = self._get_exp_id(f)
#             # 提取文件名中最后一个数字作为 Cycle 序号
#             nums = self._extract_numbers(f)
#             if not nums: continue
#             cycle_idx = nums[-1] 
            
#             if exp_id not in self.battery_groups:
#                 # 记录 exp_id 中的数字用于图例排序
#                 exp_num = nums[0] if len(nums) > 0 else 999
#                 self.battery_groups[exp_id] = {'num': exp_num, 'data': []}
            
#             try:
#                 df = pd.read_csv(os.path.join(self.data_path, f))
#                 # 借鉴预处理逻辑：取 quantity 最大值作为容量
#                 cap = df['quantity'].max() if 'quantity' in df.columns else 0
                
#                 # 异常值过滤：去除图中可能出现的垂直“尖峰”
#                 if cap > 2.0 or cap < 0.5: 
#                     continue
                
#                 # 提取路 2 物理特征：电压、电流、温度均值
#                 vit_feat = [df['volt'].mean(), df['current'].mean(), df['temp'].mean()]
                
#                 self.battery_groups[exp_id]['data'].append({
#                     'cycle': cycle_idx,
#                     'capacity': cap,
#                     'vit': vit_feat
#                 })
#             except Exception:
#                 continue

#         # 确保每个电池内部的 cycle 严格按数字从小到大排列
#         for eid in self.battery_groups:
#             self.battery_groups[eid]['data'].sort(key=lambda x: x['cycle'])

#     def plot_curves(self):
#         """绘制排序后的退化曲线"""
#         plt.figure(figsize=(12, 6))
        
#         # 按电池编号数字大小对图例进行排序 (NatureEnergy1, 2, 3...)
#         sorted_ids = sorted(self.battery_groups.keys(), 
#                            key=lambda x: self.battery_groups[x]['num'])
        
#         for exp_id in sorted_ids:
#             group = self.battery_groups[exp_id]['data']
#             if not group: continue
#             cycles = [c['cycle'] for c in group]
#             caps = [c['capacity'] for c in group]
#             plt.plot(cycles, caps, label=f'ID: {exp_id}', linewidth=1)
        
#         plt.title('Corrected Capacity Degradation Curves')
#         plt.xlabel('Cycle Number')
#         plt.ylabel('Capacity (Ah)')
#         plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='x-small', ncol=2)
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
#         plt.show()

#     def save_meta_data(self, save_path):
#         """保存为双路模型所需的 .pt 文件"""
#         final_tasks = []
#         # 保持电池顺序一致性
#         sorted_ids = sorted(self.battery_groups.keys(), key=lambda x: self.battery_groups[x]['num'])
        
#         for eid in sorted_ids:
#             group = self.battery_groups[eid]['data']
#             if len(group) < self.window_size + 1: continue
            
#             caps = np.array([g['capacity'] for g in group]).reshape(-1, 1)
#             vits = np.array([g['vit'] for g in group])
            
#             task_samples = []
#             for i in range(len(group) - self.window_size):
#                 # 构建双路元学习样本
#                 task_samples.append({
#                     'path1': torch.FloatTensor(caps[i : i + self.window_size]), # 路1: 容量
#                     'path2': torch.FloatTensor(vits[i : i + self.window_size]), # 路2: V/I/T
#                     'label': torch.FloatTensor([caps[i + self.window_size]])    # 标签: 下一周期容量
#                 })
#             final_tasks.append(task_samples)
            
#         torch.save(final_tasks, save_path)
#         print(f"成功保存 {len(final_tasks)} 个电池任务至 {save_path}")
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import os
import re
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm import tqdm
from scipy.signal import medfilt


class NEDataManager:
    def __init__(self, data_path, window_size=30, smooth_kernel=5, threshold=0.03):
        """
        :param data_path: 数据文件夹路径
        :param window_size: 滑动窗口大小
        :param smooth_kernel: 中值滤波核大小（必须为奇数）
        :param threshold: 阶跃点剔除阈值（默认3%，超过此波动的点将被修复）
        """
        self.data_path = data_path
        self.window_size = window_size
        self.smooth_kernel = smooth_kernel
        self.threshold = threshold
        self.battery_groups = {} 

    def _extract_numbers(self, text):
        return [int(s) for s in re.findall(r'\d+', text)]

    def _get_exp_id(self, filename):
        match = re.match(r'(.*)_charge', filename)
        return match.group(1) if match else "Unknown"

    def _clean_and_smooth(self, caps):
        """深度修复容量序列中的尖刺和阶跃"""
        cleaned = caps.copy()
        # 1. 局部离群值修复 (修复向下掉落的尖刺)
        for i in range(1, len(cleaned) - 1):
            prev_val = cleaned[i-1]
            next_val = cleaned[i+1]
            expected = (prev_val + next_val) / 2
            # 如果当前点比前后均值低超过阈值，则判定为非正常循环点
            if (expected - cleaned[i]) > self.threshold:
                cleaned[i] = expected
        
        # 2. 中值滤波 (消除细微锯齿)
        if len(cleaned) > self.smooth_kernel:
            cleaned = medfilt(cleaned, kernel_size=self.smooth_kernel)
        return cleaned

    def process_and_group(self):
        files = [f for f in os.listdir(self.data_path) if f.endswith('.csv')]
        # 核心：按数值顺序排列文件名
        files.sort(key=lambda x: self._extract_numbers(x))
        
        print(f"正在读取并聚合 {len(files)} 个文件...")

        for f in tqdm(files):
            exp_id = self._get_exp_id(f)
            nums = self._extract_numbers(f)
            if not nums: continue
            cycle_idx = nums[-1] 
            
            if exp_id not in self.battery_groups:
                self.battery_groups[exp_id] = {'num': nums[0] if len(nums)>0 else 0, 'data': []}
            
            try:
                df = pd.read_csv(os.path.join(self.data_path, f))
                # 借鉴预处理逻辑：优先使用 quantity，否则回退到 capacity
                if 'quantity' in df.columns:
                    cap = df['quantity'].max()
                elif 'capacity' in df.columns:
                    cap = df['capacity'].max()
                else:
                    continue
                
                if cap > 2.0 or cap < 0.4: continue # 过滤极端异常
                
                # 提取路2特征均值 (V, I, T)
                # 提取路2特征均值 (V, I, T)
                if not {'volt', 'current', 'temp'}.issubset(df.columns):
                    continue
                vit_feat = [df['volt'].mean(), df['current'].mean(), df['temp'].mean()]
                
                self.battery_groups[exp_id]['data'].append({
                    'cycle': cycle_idx,
                    'capacity': cap,
                    'vit': vit_feat
                })
            except Exception:
                continue

        # 应用平滑逻辑
        print("正在进行深度去噪处理...")
        for eid in self.battery_groups:
            self.battery_groups[eid]['data'].sort(key=lambda x: x['cycle'])
            raw_caps = np.array([d['capacity'] for d in self.battery_groups[eid]['data']])
            # 执行修复和滤波
            smoothed_caps = self._clean_and_smooth(raw_caps)
            for i, s_cap in enumerate(smoothed_caps):
                self.battery_groups[eid]['data'][i]['capacity'] = s_cap

    def plot_curves(self):
        plt.figure(figsize=(12, 6),dpi=100)
        sorted_ids = sorted(self.battery_groups.keys(), key=lambda x: self.battery_groups[x]['num'])
        for exp_id in sorted_ids:
            group = self.battery_groups[exp_id]['data']
            if not group: continue
            cycles = [c['cycle'] for c in group]
            caps = [c['capacity'] for c in group]
            plt.plot(cycles, caps, label=f'ID: {exp_id}', linewidth=1.2)
        
        plt.title('NE Capacity Degradation Curves')
        plt.xlabel('Cycle Number')
        plt.ylabel('Capacity (Ah)')
        # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='x-small', ncol=2)
        plt.grid(True, linestyle=':', alpha=0.8)
        plt.tight_layout()
        plt.xlim(xmin=0)
        plt.show()


    def save_meta_data(self, save_path):
        """保存为双路模型所需的 .pt 文件，包含归一化适配"""
        final_tasks = []
        sorted_ids = sorted(self.battery_groups.keys(), key=lambda x: self.battery_groups[x]['num'])
        
        for eid in sorted_ids:
            group = self.battery_groups[eid]['data']
            if len(group) < self.window_size + 1: continue
            
            caps = np.array([g['capacity'] for g in group]).reshape(-1, 1)
            vits = np.array([g['vit'] for g in group])
            
            # 借鉴 ChunengNormalizer 逻辑进行特征路归一化
            vits_min, vits_max = vits.min(axis=0), vits.max(axis=0)
            vits_norm = (vits - vits_min) / (vits_max - vits_min + 1e-6)
            
            task_samples = []
            for i in range(len(group) - self.window_size):
                task_samples.append({
                    'path1': torch.FloatTensor(caps[i : i + self.window_size]),
                    'path2': torch.FloatTensor(vits_norm[i : i + self.window_size]),
                    # 'path2': torch.FloatTensor(vits[i : i + self.window_size]),
                    'label': torch.FloatTensor([caps[i + self.window_size]])
                })
            final_tasks.append(task_samples)
            
        torch.save(final_tasks, save_path)
        print(f"修复后的平滑数据已保存至 {save_path}")

# --- 执行区 ---
if __name__ == "__main__":
    raw_data_dir = 'D:/qpa/SOH-estimation-by-mata-learning-main 1/NEall 2' # 请确保路径正确
    save_file_path = 'processed_NE_data_1.pt'

    # 实例化处理（threshold设为0.03代表滤除超过3%的突然跳变）
    processor = NEDataManager(data_path=raw_data_dir, window_size=50, smooth_kernel=7, threshold=0.03)
    processor.process_and_group()
    processor.plot_curves()
    processor.save_meta_data(save_file_path)