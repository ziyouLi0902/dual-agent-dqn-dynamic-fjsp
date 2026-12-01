# test_graph_state.py
# -*- coding: utf-8 -*-

from data_dynamic import (
    jobs,
    due_dates,
    new_job,
    new_due_dates,
    new_job_arrival_time
)

from ma_fjsp_env import MultiAgentFJSPEnv
from graph_state_utils import build_graph_state


if __name__ == "__main__":

    env = MultiAgentFJSPEnv(
        jobs=jobs,
        due_dates=due_dates,
        new_job=new_job,
        new_due_dates=new_due_dates,
        new_job_arrival_time=new_job_arrival_time
    )

    state = env.reset()

    print("初始普通状态向量：")
    print(state)

    graph_state = build_graph_state(env)

    print("\n初始图结构状态：")
    print("工序节点数量：", len(graph_state["operation_list"]))
    print("机器节点数量：", len(graph_state["machine_list"]))
    print("工序特征矩阵形状：", graph_state["operation_features"].shape)
    print("机器特征矩阵形状：", graph_state["machine_features"].shape)
    print("工序-机器关系矩阵形状：", graph_state["operation_machine_adj"].shape)
    print("工序前后约束矩阵形状：", graph_state["precedence_adj"].shape)
    print("展平后图状态向量长度：", len(graph_state["graph_state_vector"]))

    print("\n工序列表前5个：")
    for item in graph_state["operation_list"][:5]:
        print(item)

    print("\n机器列表：")
    print(graph_state["machine_list"])

    print("\n工序特征矩阵前5行：")
    print(graph_state["operation_features"][:5])

    print("\n机器特征矩阵：")
    print(graph_state["machine_features"])

    print("\n执行若干步调度后，再观察图状态变化")
    print("-" * 80)

    # 固定使用 MWKR + EAT 执行几步
    for step in range(10):
        next_state, reward, done, info = env.step(
            operation_action=3,  # MWKR
            machine_action=1     # EAT
        )

        print(
            f"Step {step + 1}: "
            f"{info['selected_job']}-{info['selected_operation']} "
            f"on {info['selected_machine']} "
            f"{info['start_time']}->{info['finish_time']}, "
            f"new_job_inserted={info['new_job_inserted']}"
        )

        if done:
            break

    graph_state = build_graph_state(env)

    print("\n调度后图结构状态：")
    print("工序节点数量：", len(graph_state["operation_list"]))
    print("机器节点数量：", len(graph_state["machine_list"]))
    print("工序特征矩阵形状：", graph_state["operation_features"].shape)
    print("机器特征矩阵形状：", graph_state["machine_features"].shape)
    print("工序-机器关系矩阵形状：", graph_state["operation_machine_adj"].shape)
    print("工序前后约束矩阵形状：", graph_state["precedence_adj"].shape)
    print("展平后图状态向量长度：", len(graph_state["graph_state_vector"]))

    print("\n调度后工序特征矩阵前10行：")
    print(graph_state["operation_features"][:10])

    print("\n调度后机器特征矩阵：")
    print(graph_state["machine_features"])