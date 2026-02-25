import numpy as np
import random


class BasicDSTA:
    def __init__(self, tasks, agv_num):
        self.tasks = tasks  # 初始任务序列
        self.agv_num = agv_num  # AGV数量
        self.best_seq = tasks  # 记录全局最优序列
        self.best_makespan = float('inf')  # 初始完工时间设为无穷大

    def operator_swap(self, seq):
        """算子：随机交换两个任务的位置"""
        new_seq = list(seq)  # 拷贝序列
        i, j = random.sample(range(len(new_seq)), 2)  # 随机选两个索引
        new_seq[i], new_seq[j] = new_seq[j], new_seq[i]  # 执行交换
        return tuple(new_seq)  # 返回元组格式

    def operator_move(self, seq):
        """算子：将一个任务移动到随机位置"""
        new_seq = list(seq)  # 拷贝序列
        idx = random.randint(0, len(new_seq) - 1)  # 随机选一个任务
        task = new_seq.pop(idx)  # 移除该任务
        new_seq.insert(random.randint(0, len(new_seq)), task)  # 插入新位置
        return tuple(new_seq)

    def run_simulation(self, seq):
        """模拟底层路径规划仿真 (对应论文BiGRU-D3QN-CBAM反馈)"""
        base_time = len(seq) * 2.0 / self.agv_num  # 理论基础时间
        conflict_delay = np.random.uniform(10, 50)  # 模拟随机路径冲突导致的延迟
        return base_time + conflict_delay  # 返回实际完工时间

    def optimize(self, iterations=200):
        """执行优化过程"""
        self.best_makespan = self.run_simulation(self.best_seq)  # 初始评估
        for i in range(iterations):  # 开始迭代
            # 随机选择一个算子 (DSTA的盲目性体现在此)
            op = random.choice([self.operator_swap, self.operator_move])
            new_seq = op(self.best_seq)  # 生成候选解
            new_makespan = self.run_simulation(new_seq)  # 必须进行全仿真评估

            if new_makespan < self.best_makespan:  # 贪婪准则
                self.best_makespan = new_makespan  # 更新最优值
                self.best_seq = new_seq  # 更新最优序列
        return self.best_makespan

# 实例化运行
# algo = BasicDSTA(tuple(range(800)), 40)
# print(algo.optimize())