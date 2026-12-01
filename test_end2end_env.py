##端到端调度环境；测试：
# test_end2end_env.py
# -*- coding: utf-8 -*-

import random

from data_dynamic import (
    jobs,
    due_dates,
    new_job,
    new_due_dates,
    new_job_arrival_time
)

from end2end_fjsp_env import End2EndFJSPEnv


def calculate_final_metrics(schedule, due_dates):
    """
    计算最终 Cmax 和总拖期
    """

    cmax = max(item["finish_time"] for item in schedule)

    job_completion = {}

    for item in schedule:
        job = item["job"]
        job_completion[job] = max(
            job_completion.get(job, 0),
            item["finish_time"]
        )

    total_tardiness = 0

    for job, completion_time in job_completion.items():
        total_tardiness += max(0, completion_time - due_dates[job])

    return cmax, total_tardiness


def print_schedule(schedule):
    """
    输出调度表
    """

    print("\n端到端环境调度表：")
    print("-" * 100)
    print(
        f"{'序号':<8}"
        f"{'工件':<8}"
        f"{'工序':<8}"
        f"{'机器':<8}"
        f"{'加工时间':<10}"
        f"{'开始时间':<10}"
        f"{'完成时间':<10}"
        f"{'动作编号':<10}"
        f"{'新订单事件':<12}"
    )
    print("-" * 100)

    for index, item in enumerate(schedule, start=1):
        print(
            f"{index:<8}"
            f"{item['job']:<8}"
            f"{item['operation']:<8}"
            f"{item['machine']:<8}"
            f"{item['processing_time']:<10}"
            f"{item['start_time']:<10}"
            f"{item['finish_time']:<10}"
            f"{item['action_id']:<10}"
            f"{str(item['new_job_inserted']):<12}"
        )

    print("-" * 100)


if __name__ == "__main__":

    env = End2EndFJSPEnv(
        jobs=jobs,
        due_dates=due_dates,
        new_job=new_job,
        new_due_dates=new_due_dates,
        new_job_arrival_time=new_job_arrival_time
    )

    state = env.reset()

    print("端到端动作空间大小 action_dim =", env.get_action_dim())
    print("工序节点数量 =", len(env.operation_list))
    print("机器数量 =", len(env.machine_list))
    print("理论动作数 = 工序数 × 机器数 =", len(env.operation_list), "×", len(env.machine_list))

    graph_state = env.get_graph_state()

    print("\n图状态检查：")
    print("工序特征矩阵形状：", graph_state["operation_features_norm"].shape)
    print("机器特征矩阵形状：", graph_state["machine_features_norm"].shape)
    print("工序-机器关系矩阵形状：", graph_state["operation_machine_adj"].shape)
    print("工序前后约束矩阵形状：", graph_state["precedence_adj"].shape)

    done = False
    total_reward = 0
    step_count = 0

    while not done:

        action_mask = env.get_action_mask()

        valid_actions = []

        for action_id, value in enumerate(action_mask):
            if value == 1:
                valid_actions.append(action_id)

        print(f"\nStep {step_count + 1}")
        print("当前可行动作数量：", len(valid_actions))

        # 先随机选择一个合法动作测试环境
        action_id = random.choice(valid_actions)

        next_state, reward, done, info = env.step(action_id)

        if info["invalid_action"]:
            print("出现非法动作")
            break

        event_text = "新订单插入" if info["new_job_inserted"] else ""

        print(
            f"选择动作 {action_id} | "
            f"{info['selected_job']}-{info['selected_operation']} | "
            f"{info['selected_machine']} | "
            f"{info['start_time']}->{info['finish_time']} | "
            f"reward={reward:.2f} | "
            f"{event_text}"
        )

        total_reward += reward
        step_count += 1

    print_schedule(env.schedule)

    cmax, total_tardiness = calculate_final_metrics(
        env.schedule,
        env.due_dates
    )

    print(f"Cmax = {cmax}")
    print(f"总拖期 = {total_tardiness}")
    print(f"总奖励 = {total_reward:.2f}")