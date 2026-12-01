# train_end2end_gnn_dqn.py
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

from end2end_fjsp_env import End2EndFJSPEnv
from masked_gnn_dqn_agent import MaskedGNNDQNAgent
from plot_gantt import plot_gantt_chart


def calculate_final_metrics(schedule, due_dates):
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
    env = End2EndFJSPEnv(
        jobs=jobs,
        due_dates=due_dates,
        new_job=new_job,
        new_due_dates=new_due_dates,
        new_job_arrival_time=new_job_arrival_time
    )

    return env


def evaluate_agent(agent):
    env = create_env()
    state = env.reset()

    done = False
    total_reward = 0

    old_epsilon = agent.epsilon
    agent.epsilon = 0

    while not done:

        action_mask = env.get_action_mask()

        action = agent.choose_action(
            state,
            action_mask
        )

        next_state, reward, done, info = env.step(action)

        total_reward += reward
        state = next_state

    agent.epsilon = old_epsilon

    cmax, total_tardiness = calculate_final_metrics(
        env.schedule,
        env.due_dates
    )

    return cmax, total_tardiness, total_reward, env.schedule.copy()


def train_end2end_gnn_dqn(episodes=2500):
    """
    训练带动作掩码的端到端 GNN-DQN 智能体
    """

    env = create_env()
    state = env.reset()

    operation_feature_dim = state["operation_features_norm"].shape[1]
    machine_feature_dim = state["machine_features_norm"].shape[1]
    action_dim = env.get_action_dim()

    print(f"operation_feature_dim = {operation_feature_dim}")
    print(f"machine_feature_dim = {machine_feature_dim}")
    print(f"action_dim = {action_dim}")

    agent = MaskedGNNDQNAgent(
        operation_feature_dim=operation_feature_dim,
        machine_feature_dim=machine_feature_dim,
        action_dim=action_dim,
        hidden_dim=64,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        memory_size=15000,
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

    best_model_state = None
    best_schedule = None

    for episode in range(1, episodes + 1):

        state = env.reset()

        done = False
        total_reward = 0
        losses = []

        while not done:

            action_mask = env.get_action_mask()

            action = agent.choose_action(
                state,
                action_mask
            )

            next_state, reward, done, info = env.step(action)

            next_action_mask = env.get_action_mask()

            agent.remember(
                state,
                action,
                reward,
                next_state,
                done,
                next_action_mask
            )

            loss = agent.replay()

            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward

        train_cmax, train_tardiness = calculate_final_metrics(
            env.schedule,
            env.due_dates
        )

        train_reward_history.append(total_reward)
        train_cmax_history.append(train_cmax)
        train_tardiness_history.append(train_tardiness)

        eval_cmax, eval_tardiness, eval_reward, eval_schedule = evaluate_agent(agent)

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
            best_model_state = copy.deepcopy(agent.model.state_dict())

            print(
                f"发现更优端到端GNN-DQN模型：Episode {episode}, "
                f"Eval Cmax = {best_cmax}, "
                f"Eval Tardiness = {best_tardiness}, "
                f"Eval Reward = {best_reward:.2f}"
            )

        if episode % 10 == 0:
            agent.update_target_model()

        if episode % 20 == 0:
            avg_loss = sum(losses) / len(losses) if losses else 0

            print(
                f"Episode {episode:>4} | "
                f"Train Cmax = {train_cmax:<4} | "
                f"Train Tardiness = {train_tardiness:<4} | "
                f"Train Reward = {total_reward:<7.2f} | "
                f"Eval Cmax = {eval_cmax:<4} | "
                f"Eval Tardiness = {eval_tardiness:<4} | "
                f"Eval Reward = {eval_reward:<7.2f} | "
                f"Epsilon = {agent.epsilon:<6.3f} | "
                f"Loss = {avg_loss:.4f}"
            )

    if best_model_state is not None:
        agent.model.load_state_dict(best_model_state)
        agent.update_target_model()

    print("\n端到端GNN-DQN训练完成")
    print(f"贪心测试最佳 Cmax = {best_cmax}")
    print(f"贪心测试最佳总拖期 = {best_tardiness}")
    print(f"贪心测试最佳总奖励 = {best_reward:.2f}")

    return (
        agent,
        train_reward_history,
        train_cmax_history,
        train_tardiness_history,
        eval_reward_history,
        eval_cmax_history,
        eval_tardiness_history,
        best_schedule
    )


def test_end2end_agent(agent):
    env = create_env()
    state = env.reset()

    done = False
    total_reward = 0

    old_epsilon = agent.epsilon
    agent.epsilon = 0

    print("\n端到端GNN-DQN测试过程：")
    print("-" * 120)

    while not done:

        action_mask = env.get_action_mask()

        action = agent.choose_action(
            state,
            action_mask
        )

        next_state, reward, done, info = env.step(action)

        total_reward += reward

        event_text = "新订单插入" if info["new_job_inserted"] else ""

        print(
            f"动作：{action:<4} | "
            f"工序：{info['selected_job']}-{info['selected_operation']:<4} | "
            f"机器：{info['selected_machine']:<3} | "
            f"开始：{info['start_time']:<3} | "
            f"完成：{info['finish_time']:<3} | "
            f"奖励：{reward:<6.2f} | "
            f"{event_text}"
        )

        state = next_state

    agent.epsilon = old_epsilon

    cmax, total_tardiness = calculate_final_metrics(
        env.schedule,
        env.due_dates
    )

    print("-" * 120)
    print(f"端到端GNN-DQN最终 Cmax = {cmax}")
    print(f"端到端GNN-DQN最终总拖期 = {total_tardiness}")
    print(f"端到端GNN-DQN总奖励 = {total_reward:.2f}")

    return env.schedule, cmax, total_tardiness, total_reward, env.due_dates


def print_schedule(schedule):
    print("\n端到端GNN-DQN最终调度表：")
    print("-" * 110)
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
    print("-" * 110)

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

    print("-" * 110)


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
    plt.title("End-to-End GNN-DQN Reward Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(train_cmax_history, label="Train Cmax")
    plt.plot(eval_cmax_history, label="Eval Cmax")
    plt.xlabel("Episode")
    plt.ylabel("Cmax")
    plt.title("End-to-End GNN-DQN Cmax Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(train_tardiness_history, label="Train Tardiness")
    plt.plot(eval_tardiness_history, label="Eval Tardiness")
    plt.xlabel("Episode")
    plt.ylabel("Total Tardiness")
    plt.title("End-to-End GNN-DQN Tardiness Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def convert_schedule_for_gantt(schedule):
    converted_schedule = []

    for item in schedule:
        new_item = item.copy()
        new_item["rule"] = f"Action-{item['action_id']}"
        converted_schedule.append(new_item)

    return converted_schedule


if __name__ == "__main__":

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
        episodes=2500
    )

    schedule, cmax, total_tardiness, total_reward, final_due_dates = test_end2end_agent(agent)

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