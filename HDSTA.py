import numpy as np
import random
import time


class HDSTA_Optimizer:
    """
    HDSTA算法：引入深度代理模型预筛选机制的对比算法
    特点：具备预判能力（控制层协同），但变异策略（算子选择）仍为随机
    """

    def __init__(self, tasks, agv_num):
        self.agv_num = agv_num  # 仿真设定的AGV数量
        self.current_seq = tuple(tasks)  # 当前搜索的任务分配序列
        self.best_seq = tuple(tasks)  # 记录全局最优序列
        self.best_makespan = float('inf')  # 全局最优完工时间指标
        self.alpha_tol = 0.1  # 论文5.3.3节定义的预测容忍系数 (Tolerance)

    def operator_swap(self, seq):
        """变异算子1：交换位置"""
        new_list = list(seq)
        idx1, idx2 = random.sample(range(len(new_list)), 2)
        new_list[idx1], new_list[idx2] = new_list[idx2], new_list[idx1]
        return tuple(new_list)

    def operator_move(self, seq):
        """变异算子2：移动位置"""
        new_list = list(seq)
        idx = random.randint(0, len(new_list) - 1)
        task = new_list.pop(idx)
        new_list.insert(random.randint(0, len(new_list)), task)
        return tuple(new_list)

    def operator_symmetry(self, seq):
        """变异算子3：对称变换"""
        new_list = list(seq)
        idx1, idx2 = sorted(random.sample(range(len(new_list)), 2))
        new_list[idx1:idx2] = reversed(new_list[idx1:idx2])
        return tuple(new_list)

    def deep_surrogate_predict(self, seq):
        """
        模拟深度代理模型预测过程 (对应论文5.3.2节 Swin-FasterNet-CNN)
        回归预测当前序列在底层执行时可能的最大完工时间
        """
        # 实际应用中会加载模型权重文件，此处模拟回归预测逻辑
        base_time = len(seq) * 1.8 / self.agv_num
        # 模拟模型根据时空特征提取出的潜在拥堵预测
        predicted_makespan = base_time + random.uniform(5, 15)
        return predicted_makespan

    def run_path_simulation(self, seq):
        """
        模拟底层路径规划执行反馈 (对应论文第四章 BiGRU-D3QN-CBAM)
        此过程在物理仿真引擎中进行，计算开销巨大
        """
        # 模拟真实的路径冲突和避让造成的延迟反馈
        actual_delay = np.random.exponential(20)  # 指数分布模拟突发拥堵
        makespan_actual = (len(seq) * 1.8 / self.agv_num) + actual_delay
        return makespan_actual

    def optimize(self, iterations=200):
        """执行优化逻辑"""
        print("HDSTA (Proxy-based) 优化启动...")

        # 初始评估
        self.best_makespan = self.run_path_simulation(self.current_seq)

        for g in range(iterations):
            # 1. 随机选择变异算子 (HDSTA的局限性：算子选择不具备自适应性)
            op = random.choice([self.operator_swap, self.operator_move, self.operator_symmetry])
            candidate_seq = op(self.best_seq)

            # 2. 调用深度代理模型进行前瞻性质量评估 (对应论文5.3.3节 预筛选)
            t_pred = self.deep_surrogate_predict(candidate_seq)

            # 3. 协同筛选决策 (Pruning Strategy)
            # 如果预测完工时间远差于当前最优(超过容忍度)，则直接剪枝，跳过仿真
            if t_pred < self.best_makespan * (1 + self.alpha_tol):
                # 4. 通过筛选，进入耗时长的真实仿真阶段
                t_actual = self.run_path_simulation(candidate_seq)

                # 5. 更新全局最优解
                if t_actual < self.best_makespan:
                    self.best_makespan = t_actual
                    self.best_seq = candidate_seq
            else:
                # 代理模型判定为“劣质解”，有效避免了无效仿真计算
                continue

        return self.best_seq, self.best_makespan


if __name__ == "__main__":
    # 模拟场景4：40台AGV，800个任务
    tasks_initial = list(range(800))
    hdsta_algo = HDSTA_Optimizer(tasks_initial, 40)

    start_time = time.time()
    best_seq, result = hdsta_algo.optimize(200)
    end_time = time.time()

    print(f"优化结果: {result:.2f} s")
    print(f"算法耗时: {end_time - start_time:.2f} s")