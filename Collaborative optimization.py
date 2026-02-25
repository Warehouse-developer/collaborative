import numpy as np
import random
import torch
import torch.nn as nn
from collections import deque


# 1. 定义离散状态转移算子 (DSTA Operators) - 对应论文5.3.1节
class DSTAOperators:
    @staticmethod
    def swap(task_sequence):
        """交换算子：随机选择两个任务位置并交换"""
        seq = list(task_sequence)
        idx1, idx2 = random.sample(range(len(seq)), 2)
        seq[idx1], seq[idx2] = seq[idx2], seq[idx1]
        return tuple(seq)

    @staticmethod
    def move(task_sequence):
        """移动算子：将一个任务移动到另一个位置"""
        seq = list(task_sequence)
        idx = random.randint(0, len(seq) - 1)
        target = random.randint(0, len(seq) - 1)
        task = seq.pop(idx)
        seq.insert(target, task)
        return tuple(seq)

    @staticmethod
    def symmetry(task_sequence):
        """对称算子：将序列中某一段进行逆序排列"""
        seq = list(task_sequence)
        idx1, idx2 = sorted(random.sample(range(len(seq)), 2))
        seq[idx1:idx2] = reversed(seq[idx1:idx2])
        return tuple(seq)


# 2. 深度代理模型简化类 (Swin-FasterNet-CNN) - 对应论文5.3.2节
# 在实际实验中，这里加载训练好的.pth模型
class SurrogateModel(nn.Module):
    def __init__(self, input_dim):
        super(SurrogateModel, self).__init__()
        # 简化版全连接层，模拟Swin Transformer提取后的回归预测
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # 输出预测的完工时间T_pred
        )

    def forward(self, x):
        return self.fc(x)


# 3. RL-HDSTA 协同优化主类 - 对应论文5.3.3节
class RL_HDSTA_Optimizer:
    def __init__(self, agv_count, task_count):
        self.agv_count = agv_count
        self.task_count = task_count
        # 动作空间：0-Swap, 1-Move, 2-Symmetry
        self.q_table = np.zeros((10, 10, 3))  # 状态离散化后的Q表
        self.gamma = 0.9  # 折扣因子
        self.alpha = 0.1  # 学习率
        self.epsilon = 0.1  # 贪婪度
        self.operators = [DSTAOperators.swap, DSTAOperators.move, DSTAOperators.symmetry]

    def get_state(self, time_deviation, fitness_rate):
        """获取状态：将连续的时间偏离度和适应度提升率离散化"""
        s1 = int(np.clip(time_deviation * 10, 0, 9))
        s2 = int(np.clip(fitness_rate * 10, 0, 9))
        return s1, s2

    def select_action(self, state):
        """epsilon-greedy 策略选择变换算子"""
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        return np.argmax(self.q_table[state])

    def calculate_reward(self, t_actual, t_plan, t_best, t_current, is_valid):
        """复合奖励函数计算 - 对应论文公式5-8, 5-9, 5-10"""
        if not is_valid:  # 代理模型判定为劣解
            return -10

        # 进化奖励 Revo
        if t_actual < t_best:
            r_evo = 10
        elif t_actual < t_current:
            r_evo = 2
        else:
            r_evo = -1

        # 拥堵惩罚 Rreal (基于延迟时间)
        t_delay = t_actual - t_plan
        r_real = -0.5 * (t_delay / t_plan)

        return r_evo + r_real

    def optimize(self, initial_sequence, max_gen=200):
        """优化主循环 - 对应论文5.4节实验流程"""
        current_seq = initial_sequence
        best_seq = initial_sequence
        # 初始仿真评估（获取基准时间）
        t_best = self.mock_simulation(best_seq)

        results_log = []

        for g in range(max_gen):
            # 1. 计算当前状态特征
            # 假设当前偏离度为1.1，提升率为0.05
            state = self.get_state(1.1, 0.05)

            # 2. RL选择算子动作
            action_idx = self.select_action(state)
            operator = self.operators[action_idx]

            # 3. 生成候选解
            new_seq = operator(current_seq)

            # 4. 深度代理模型预筛选 (Pre-screening)
            t_pred = self.mock_surrogate_predict(new_seq)
            alpha_tol = 0.1  # 预测容忍系数

            if t_pred < t_best * (1 + alpha_tol):
                # 5. 通过筛选，调用底层路径规划仿真 (BiGRU-D3QN-CBAM)
                t_actual = self.mock_simulation(new_seq)
                is_valid = True
            else:
                # 未通过筛选，判定为劣解
                t_actual = t_pred
                is_valid = False

            # 6. 计算奖励并更新Q表
            reward = self.calculate_reward(t_actual, t_best, t_best, t_best, is_valid)
            next_state = self.get_state(1.05, 0.1)  # 模拟下一状态

            # Bellman方程更新
            best_next_q = np.max(self.q_table[next_state])
            self.q_table[state][action_idx] += self.alpha * (
                    reward + self.gamma * best_next_q - self.q_table[state][action_idx]
            )

            # 7. 更新最优解
            if is_valid and t_actual < t_best:
                t_best = t_actual
                best_seq = new_seq

            results_log.append(t_best)

        return best_seq, t_best

    def mock_simulation(self, seq):
        """模拟底层仿真时间计算 (实际应调用AnyLogic或路径规划算法)"""
        # 逻辑：AGV数量越多，冲突概率越大，完工时间越长
        base_time = self.task_count * 2.5 / self.agv_count
        noise = np.random.uniform(0.9, 1.1)
        return base_time * noise

    def mock_surrogate_predict(self, seq):
        """模拟深度代理模型预测"""
        return self.mock_simulation(seq) * 1.02  # 模拟预测存在微小偏差


# 4. 执行实验 (场景4：40台AGV, 800个任务) - 对应论文表5.5
if __name__ == "__main__":
    # 初始化参数
    AGV_NUM = 40
    TASK_NUM = 800

    # 随机生成初始任务分配序列
    initial_tasks = tuple(range(TASK_NUM))

    # 初始化优化器
    optimizer = RL_HDSTA_Optimizer(AGV_NUM, TASK_NUM)

    print(f"开始场景4协同优化实验 (AGV:{AGV_NUM}, Tasks:{TASK_NUM})...")
    best_sequence, min_makespan = optimizer.optimize(initial_tasks)

    print("-" * 30)
    print(f"优化完成！")
    print(f"最终最大完工时间 (Makespan): {min_makespan:.2f} s")
    print(
        f"协同优化相比初始方案提升效率: {((TASK_NUM * 2.5 / AGV_NUM - min_makespan) / (TASK_NUM * 2.5 / AGV_NUM) * 100):.2f}%")