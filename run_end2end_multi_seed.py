##用不同随机种子重复训练端到端 GNN-DQN，最后输出统计结果

# run_end2end_multi_seed.py
# -*- coding: utf-8 -*-

"""
端到端 GNN-DQN 多随机种子重复实验

目的：
1. 验证端到端 GNN-DQN 的稳定性；
2. 统计 Cmax、总拖期、总奖励的平均值、最优值和标准差；
3. 为论文实验结果表提供数据。
"""

import random
import numpy as np
import torch
import pandas as pd

from train_end2end_gnn_dqn import (
    train_end2end_gnn_dqn,
    evaluate_agent
)


def set_random_seed(seed):
    """
    设置随机种子，尽量保证实验可复现。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_multi_seed_experiment(seeds, episodes=1500):
    """
    多随机种子重复训练
    """

    results = []

    for index, seed in enumerate(seeds, start=1):

        print("\n" + "=" * 100)
        print(f"开始第 {index} 次实验 | Seed = {seed} | Episodes = {episodes}")
        print("=" * 100)

        set_random_seed(seed)

        (
            agent,
            train_reward_history,
            train_cmax_history,
            train_tardiness_history,
            eval_reward_history,
            eval_cmax_history,
            eval_tardiness_history,
            best_schedule
        ) = train_end2end_gnn_dqn(
            episodes=episodes
        )

        cmax, total_tardiness, total_reward, schedule = evaluate_agent(agent)

        result = {
            "seed": seed,
            "episodes": episodes,
            "cmax": cmax,
            "total_tardiness": total_tardiness,
            "total_reward": total_reward,
            "schedule_length": len(schedule)
        }

        results.append(result)

        print("\n本次实验结果：")
        print(f"Seed = {seed}")
        print(f"Cmax = {cmax}")
        print(f"Total Tardiness = {total_tardiness}")
        print(f"Total Reward = {total_reward:.2f}")
        print(f"Schedule Length = {len(schedule)}")

    return results


def print_summary(results):
    """
    输出统计结果
    """

    df = pd.DataFrame(results)

    print("\n" + "=" * 100)
    print("多随机种子实验明细")
    print("=" * 100)
    print(df)

    print("\n" + "=" * 100)
    print("统计结果")
    print("=" * 100)

    summary = {
        "Cmax_min": df["cmax"].min(),
        "Cmax_mean": df["cmax"].mean(),
        "Cmax_std": df["cmax"].std(),

        "Tardiness_min": df["total_tardiness"].min(),
        "Tardiness_mean": df["total_tardiness"].mean(),
        "Tardiness_std": df["total_tardiness"].std(),

        "Reward_max": df["total_reward"].max(),
        "Reward_mean": df["total_reward"].mean(),
        "Reward_std": df["total_reward"].std()
    }

    for key, value in summary.items():
        print(f"{key}: {value:.4f}")

    df.to_csv(
        "end2end_gnn_dqn_multi_seed_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n结果已保存到：end2end_gnn_dqn_multi_seed_results.csv")


if __name__ == "__main__":

    # 如果时间很长，可以先用 3 个种子测试
    seeds = [1, 2, 3]

    # 如果电脑性能允许，后续可以改成：
    # seeds = [1, 2, 3, 4, 5]

    results = run_multi_seed_experiment(
        seeds=seeds,
        episodes=1500
    )

    print_summary(results)