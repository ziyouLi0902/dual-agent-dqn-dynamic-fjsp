##轻量版 GNN-DQN 智能体训练
##此文件夹负责训练
##Operation GNN-DQN Agent
## Machine GNN-DQN Agent
# train_ma_gnn_dqn.py
# -*- coding: utf-8 -*-

import copy
import matplotlib.pyplot as plt

from data_dynamic import (
    jobs,
    due_dates,
    new_job,
    new_due_dates,
    new_job_arrival_time
)

from ma_fjsp_env import MultiAgentFJSPEnv
from gnn_dqn_agent import GNNDQNAgent
from plot_gantt import plot_gantt_chart
from graph_state_utils import build_graph_state


def get_graph_state(env):
    """
    获取图结构状态字典
    """

    return build_graph_state(env)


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


def create_env():
    """
    创建环境
    """

    env = MultiAgentFJSPEnv(
        jobs=jobs,
        due_dates=due_dates,
        new_job=new_job,
        new_due_dates=new_due_dates,
        new_job_arrival_time=new_job_arrival_time
    )

    return env


def evaluate_agents(operation_agent, machine_agent):
    """
    贪心评估
    """

    env = create_env()
    env.reset()

    state = get_graph_state(env)

    done = False
    total_reward = 0

    old_epsilon_op = operation_agent.epsilon
    old_epsilon_machine = machine_agent.epsilon

    operation_agent.epsilon = 0
    machine_agent.epsilon = 0

    while not done:

        operation_action = operation_agent.choose_action(state)
        machine_action = machine_agent.choose_action(state)

        _, reward, done, info = env.step(
            operation_action,
            machine_action
        )

        next_state = get_graph_state(env)

        total_reward += reward
        state = next_state

    operation_agent.epsilon = old_epsilon_op
    machine_agent.epsilon = old_epsilon_machine

    cmax, total_tardiness = calculate_final_metrics(
        env.schedule,
        env.due_dates
    )

    return cmax, total_tardiness, total_reward, env.schedule.copy()


def train_ma_gnn_dqn(episodes=2000):
    """
    训练真正图神经网络特征提取的双智能体DQN
    """

    env = create_env()
    env.reset()

    graph_state = get_graph_state(env)

    operation_feature_dim = graph_state["operation_features_norm"].shape[1]
    machine_feature_dim = graph_state["machine_features_norm"].shape[1]

    print(f"工序节点特征维度 operation_feature_dim = {operation_feature_dim}")
    print(f"机器节点特征维度 machine_feature_dim = {machine_feature_dim}")
    print(f"工序节点数量 = {graph_state['operation_features_norm'].shape[0]}")
    print(f"机器节点数量 = {graph_state['machine_features_norm'].shape[0]}")

    operation_agent = GNNDQNAgent(
        operation_feature_dim=operation_feature_dim,
        machine_feature_dim=machine_feature_dim,
        action_dim=4,
        hidden_dim=64,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        memory_size=10000,
        batch_size=32
    )

    machine_agent = GNNDQNAgent(
        operation_feature_dim=operation_feature_dim,
        machine_feature_dim=machine_feature_dim,
        action_dim=4,
        hidden_dim=64,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        memory_size=10000,
        batch_size=32
    )

    train_reward_history = []
    train_cmax_history = []
    train_tardiness_history = []

    eval_reward_history = []
    eval_cmax_history = []
    eval_tardiness_history = []

    best_cmax = float("inf")
    best_tardiness = float("inf")
    best_reward = -float("inf")

    best_schedule = None
    best_operation_model_state = None
    best_machine_model_state = None

    for episode in range(1, episodes + 1):

        env.reset()
        state = get_graph_state(env)

        done = False
        total_reward = 0
        op_losses = []
        machine_losses = []

        while not done:

            operation_action = operation_agent.choose_action(state)
            machine_action = machine_agent.choose_action(state)

            _, reward, done, info = env.step(
                operation_action,
                machine_action
            )

            next_state = get_graph_state(env)

            operation_agent.remember(
                state,
                operation_action,
                reward,
                next_state,
                done
            )

            machine_agent.remember(
                state,
                machine_action,
                reward,
                next_state,
                done
            )

            op_loss = operation_agent.replay()
            machine_loss = machine_agent.replay()

            if op_loss is not None:
                op_losses.append(op_loss)

            if machine_loss is not None:
                machine_losses.append(machine_loss)

            state = next_state
            total_reward += reward

        train_cmax, train_tardiness = calculate_final_metrics(
            env.schedule,
            env.due_dates
        )

        train_reward_history.append(total_reward)
        train_cmax_history.append(train_cmax)
        train_tardiness_history.append(train_tardiness)

        eval_cmax, eval_tardiness, eval_reward, eval_schedule = evaluate_agents(
            operation_agent,
            machine_agent
        )

        eval_reward_history.append(eval_reward)
        eval_cmax_history.append(eval_cmax)
        eval_tardiness_history.append(eval_tardiness)

        is_better = False

        if eval_cmax < best_cmax:
            is_better = True
        elif eval_cmax == best_cmax and eval_tardiness < best_tardiness:
            is_better = True
        elif (
            eval_cmax == best_cmax
            and eval_tardiness == best_tardiness
            and eval_reward > best_reward
        ):
            is_better = True

        if is_better:
            best_cmax = eval_cmax
            best_tardiness = eval_tardiness
            best_reward = eval_reward
            best_schedule = eval_schedule.copy()

            best_operation_model_state = copy.deepcopy(
                operation_agent.model.state_dict()
            )

            best_machine_model_state = copy.deepcopy(
                machine_agent.model.state_dict()
            )

            print(
                f"发现更优GNN双智能体模型：Episode {episode}, "
                f"Eval Cmax = {best_cmax}, "
                f"Eval Tardiness = {best_tardiness}, "
                f"Eval Reward = {best_reward:.2f}"
            )

        if episode % 10 == 0:
            operation_agent.update_target_model()
            machine_agent.update_target_model()

        if episode % 20 == 0:
            avg_op_loss = sum(op_losses) / len(op_losses) if op_losses else 0
            avg_machine_loss = sum(machine_losses) / len(machine_losses) if machine_losses else 0

            print(
                f"Episode {episode:>4} | "
                f"Train Cmax = {train_cmax:<4} | "
                f"Train Tardiness = {train_tardiness:<4} | "
                f"Train Reward = {total_reward:<6.2f} | "
                f"Eval Cmax = {eval_cmax:<4} | "
                f"Eval Tardiness = {eval_tardiness:<4} | "
                f"Eval Reward = {eval_reward:<6.2f} | "
                f"Eps-Op = {operation_agent.epsilon:<6.3f} | "
                f"Eps-Mac = {machine_agent.epsilon:<6.3f} | "
                f"Loss-Op = {avg_op_loss:.4f} | "
                f"Loss-Mac = {avg_machine_loss:.4f}"
            )

    if best_operation_model_state is not None:
        operation_agent.model.load_state_dict(best_operation_model_state)
        operation_agent.update_target_model()

    if best_machine_model_state is not None:
        machine_agent.model.load_state_dict(best_machine_model_state)
        machine_agent.update_target_model()

    print("\nGNN双智能体DQN训练完成")
    print(f"贪心测试最佳 Cmax = {best_cmax}")
    print(f"贪心测试最佳总拖期 = {best_tardiness}")
    print(f"贪心测试最佳总奖励 = {best_reward:.2f}")

    return (
        operation_agent,
        machine_agent,
        train_reward_history,
        train_cmax_history,
        train_tardiness_history,
        eval_reward_history,
        eval_cmax_history,
        eval_tardiness_history,
        best_schedule
    )


def test_ma_gnn_dqn(operation_agent, machine_agent):
    """
    测试GNN双智能体DQN
    """

    env = create_env()
    env.reset()

    state = get_graph_state(env)

    done = False
    total_reward = 0

    operation_action_names = {
        0: "FIFO",
        1: "SPT",
        2: "EDD",
        3: "MWKR"
    }

    machine_action_names = {
        0: "SPT_MACHINE",
        1: "EAT",
        2: "LUM",
        3: "RANDOM"
    }

    old_epsilon_op = operation_agent.epsilon
    old_epsilon_machine = machine_agent.epsilon

    operation_agent.epsilon = 0
    machine_agent.epsilon = 0

    print("\nGNN双智能体DQN测试过程：")
    print("-" * 135)

    while not done:

        operation_action = operation_agent.choose_action(state)
        machine_action = machine_agent.choose_action(state)

        _, reward, done, info = env.step(
            operation_action,
            machine_action
        )

        next_state = get_graph_state(env)

        total_reward += reward

        event_text = "新订单插入" if info["new_job_inserted"] else ""

        print(
            f"工序动作：{operation_action_names[operation_action]:<5} | "
            f"机器动作：{machine_action_names[machine_action]:<12} | "
            f"工序：{info['selected_job']}-{info['selected_operation']:<4} | "
            f"机器：{info['selected_machine']:<3} | "
            f"开始：{info['start_time']:<3} | "
            f"完成：{info['finish_time']:<3} | "
            f"奖励：{reward:<5.2f} | "
            f"{event_text}"
        )

        state = next_state

    operation_agent.epsilon = old_epsilon_op
    machine_agent.epsilon = old_epsilon_machine

    cmax, total_tardiness = calculate_final_metrics(
        env.schedule,
        env.due_dates
    )

    print("-" * 135)
    print(f"GNN双智能体DQN最终 Cmax = {cmax}")
    print(f"GNN双智能体DQN最终总拖期 = {total_tardiness}")
    print(f"GNN双智能体DQN总奖励 = {total_reward:.2f}")

    return env.schedule, cmax, total_tardiness, total_reward, env.due_dates


def print_schedule(schedule):
    """
    输出最终调度表
    """

    print("\nGNN双智能体DQN最终调度表：")
    print("-" * 130)
    print(
        f"{'序号':<8}"
        f"{'工件':<8}"
        f"{'工序':<8}"
        f"{'机器':<8}"
        f"{'加工时间':<10}"
        f"{'开始时间':<10}"
        f"{'完成时间':<10}"
        f"{'工序规则':<10}"
        f"{'机器规则':<15}"
        f"{'新订单事件':<12}"
    )
    print("-" * 130)

    for index, item in enumerate(schedule, start=1):
        print(
            f"{index:<8}"
            f"{item['job']:<8}"
            f"{item['operation']:<8}"
            f"{item['machine']:<8}"
            f"{item['processing_time']:<10}"
            f"{item['start_time']:<10}"
            f"{item['finish_time']:<10}"
            f"{item['operation_rule']:<10}"
            f"{item['machine_rule']:<15}"
            f"{str(item['new_job_inserted']):<12}"
        )

    print("-" * 130)


def plot_training_curve(
    train_reward_history,
    train_cmax_history,
    train_tardiness_history,
    eval_reward_history,
    eval_cmax_history,
    eval_tardiness_history
):

    plt.figure(figsize=(10, 5))
    plt.plot(train_reward_history, label="Train Reward")
    plt.plot(eval_reward_history, label="Eval Reward")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("GNN Multi-Agent DQN Reward Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(train_cmax_history, label="Train Cmax")
    plt.plot(eval_cmax_history, label="Eval Cmax")
    plt.xlabel("Episode")
    plt.ylabel("Cmax")
    plt.title("GNN Multi-Agent DQN Cmax Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(train_tardiness_history, label="Train Tardiness")
    plt.plot(eval_tardiness_history, label="Eval Tardiness")
    plt.xlabel("Episode")
    plt.ylabel("Total Tardiness")
    plt.title("GNN Multi-Agent DQN Tardiness Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def convert_schedule_for_gantt(schedule):
    """
    兼容甘特图。
    """

    converted_schedule = []

    for item in schedule:
        new_item = item.copy()
        new_item["rule"] = f"{item['operation_rule']}/{item['machine_rule']}"
        converted_schedule.append(new_item)

    return converted_schedule


if __name__ == "__main__":

    (
        operation_agent,
        machine_agent,
        train_reward_history,
        train_cmax_history,
        train_tardiness_history,
        eval_reward_history,
        eval_cmax_history,
        eval_tardiness_history,
        best_schedule
    ) = train_ma_gnn_dqn(
        episodes=2000
    )

    schedule, cmax, total_tardiness, total_reward, final_due_dates = test_ma_gnn_dqn(
        operation_agent,
        machine_agent
    )

    print_schedule(schedule)

    plot_training_curve(
        train_reward_history,
        train_cmax_history,
        train_tardiness_history,
        eval_reward_history,
        eval_cmax_history,
        eval_tardiness_history
    )

    gantt_schedule = convert_schedule_for_gantt(schedule)
    plot_gantt_chart(gantt_schedule)