# masked_gnn_dqn_agent.py
# -*- coding: utf-8 -*-

"""
带动作掩码的端到端 GNN-DQN 智能体

特点：
1. 输入：图结构状态；
2. 输出：每个 operation-machine 动作的 Q 值；
3. 使用 action mask 屏蔽非法动作；
4. 智能体直接选择具体“工序-机器”组合；
5. 在每个 operation-machine pair 的 Q 值计算中加入：
   - 是否可加工 feasible_feature
   - 工序-机器加工时间 processing_time_feature
"""

import random
import copy
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


class End2EndGNNQNetwork(nn.Module):
    """
    端到端 GNN-Q 网络

    输入：
        operation_features
        machine_features
        operation_machine_adj
        processing_time_matrix
        precedence_adj

    输出：
        每一个 operation-machine pair 的 Q 值。
    """

    def __init__(
        self,
        operation_feature_dim,
        machine_feature_dim,
        hidden_dim,
        action_dim
    ):
        super(End2EndGNNQNetwork, self).__init__()

        self.hidden_dim = hidden_dim
        self.action_dim = action_dim

        # 工序节点编码
        self.operation_encoder = nn.Sequential(
            nn.Linear(operation_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 机器节点编码
        self.machine_encoder = nn.Sequential(
            nn.Linear(machine_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 工序节点消息融合
        # 输入包括：
        # 1. 工序自身嵌入
        # 2. 可加工机器传来的消息
        # 3. 前序工序传来的消息
        self.operation_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 机器节点消息融合
        # 输入包括：
        # 1. 机器自身嵌入
        # 2. 可加工工序传来的消息
        self.machine_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 对每个 operation-machine pair 计算 Q 值
        #
        # pair 表示包括：
        # 1. 工序嵌入 hidden_dim
        # 2. 机器嵌入 hidden_dim
        # 3. 是否可加工 feasible_feature 1维
        # 4. 加工时间 processing_time_feature 1维
        self.pair_q_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        operation_features,
        machine_features,
        operation_machine_adj,
        processing_time_matrix,
        precedence_adj
    ):
        """
        前向传播。

        输入维度：
            operation_features:       [batch, num_ops, op_feat_dim]
            machine_features:         [batch, num_machines, machine_feat_dim]
            operation_machine_adj:    [batch, num_ops, num_machines]
            processing_time_matrix:   [batch, num_ops, num_machines]
            precedence_adj:           [batch, num_ops, num_ops]

        输出：
            q_values: [batch, num_ops * num_machines]
        """

        batch_size = operation_features.shape[0]
        num_ops = operation_features.shape[1]
        num_machines = machine_features.shape[1]

        # 1. 编码工序节点和机器节点
        op_h = self.operation_encoder(operation_features)
        machine_h = self.machine_encoder(machine_features)

        # 2. 机器 -> 工序消息
        # 每个工序从其可加工机器接收消息
        op_machine_degree = operation_machine_adj.sum(dim=2, keepdim=True) + 1e-6
        machine_to_op_msg = torch.bmm(
            operation_machine_adj,
            machine_h
        ) / op_machine_degree

        # 3. 前序工序 -> 当前工序消息
        # precedence_adj[i][j] = 1 表示 i -> j
        # 所以对每个 j，需要接收 i 的消息
        pred_adj = precedence_adj.transpose(1, 2)
        pred_degree = pred_adj.sum(dim=2, keepdim=True) + 1e-6
        pred_msg = torch.bmm(pred_adj, op_h) / pred_degree

        # 4. 更新工序节点嵌入
        op_input = torch.cat(
            [op_h, machine_to_op_msg, pred_msg],
            dim=2
        )

        op_h_updated = self.operation_update(op_input)

        # 5. 工序 -> 机器消息
        machine_degree = operation_machine_adj.transpose(1, 2).sum(
            dim=2,
            keepdim=True
        ) + 1e-6

        op_to_machine_msg = torch.bmm(
            operation_machine_adj.transpose(1, 2),
            op_h_updated
        ) / machine_degree

        # 6. 更新机器节点嵌入
        machine_input = torch.cat(
            [machine_h, op_to_machine_msg],
            dim=2
        )

        machine_h_updated = self.machine_update(machine_input)

        # 7. 构建所有 operation-machine pair 的表示
        op_expand = op_h_updated.unsqueeze(2).repeat(
            1,
            1,
            num_machines,
            1
        )

        machine_expand = machine_h_updated.unsqueeze(1).repeat(
            1,
            num_ops,
            1,
            1
        )

        feasible_feature = operation_machine_adj.unsqueeze(-1)
        processing_time_feature = processing_time_matrix.unsqueeze(-1)

        pair_embedding = torch.cat(
            [
                op_expand,
                machine_expand,
                feasible_feature,
                processing_time_feature
            ],
            dim=3
        )

        # 8. 对每个 pair 输出 Q 值
        pair_q_values = self.pair_q_layer(pair_embedding).squeeze(-1)

        q_values = pair_q_values.reshape(
            batch_size,
            num_ops * num_machines
        )

        return q_values


class MaskedGNNDQNAgent:
    """
    带动作掩码的 GNN-DQN 智能体
    """

    def __init__(
        self,
        operation_feature_dim,
        machine_feature_dim,
        action_dim,
        hidden_dim=64,
        learning_rate=0.001,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        memory_size=10000,
        batch_size=32
    ):
        self.operation_feature_dim = operation_feature_dim
        self.machine_feature_dim = machine_feature_dim
        self.action_dim = action_dim

        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size

        self.memory = deque(maxlen=memory_size)

        self.model = End2EndGNNQNetwork(
            operation_feature_dim=operation_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim
        )

        self.target_model = End2EndGNNQNetwork(
            operation_feature_dim=operation_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim
        )

        self.update_target_model()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.loss_fn = nn.MSELoss()

    def update_target_model(self):
        """
        同步目标网络
        """
        self.target_model.load_state_dict(self.model.state_dict())

    def graph_state_to_tensors(self, graph_state):
        """
        单个图状态转 tensor。
        """

        operation_features = torch.FloatTensor(
            graph_state["operation_features_norm"]
        ).unsqueeze(0)

        machine_features = torch.FloatTensor(
            graph_state["machine_features_norm"]
        ).unsqueeze(0)

        operation_machine_adj = torch.FloatTensor(
            graph_state["operation_machine_adj"]
        ).unsqueeze(0)

        processing_time_matrix = torch.FloatTensor(
            graph_state["processing_time_matrix_norm"]
        ).unsqueeze(0)

        precedence_adj = torch.FloatTensor(
            graph_state["precedence_adj"]
        ).unsqueeze(0)

        return (
            operation_features,
            machine_features,
            operation_machine_adj,
            processing_time_matrix,
            precedence_adj
        )

    def choose_action(self, graph_state, action_mask):
        """
        带 mask 的 epsilon-greedy 动作选择。

        只允许从 action_mask = 1 的动作中选择。
        """

        valid_actions = np.where(action_mask == 1)[0]

        if len(valid_actions) == 0:
            raise ValueError("当前没有合法动作，请检查环境。")

        # 探索：随机选择合法动作
        if random.random() < self.epsilon:
            return int(random.choice(valid_actions))

        (
            operation_features,
            machine_features,
            operation_machine_adj,
            processing_time_matrix,
            precedence_adj
        ) = self.graph_state_to_tensors(graph_state)

        with torch.no_grad():
            q_values = self.model(
                operation_features,
                machine_features,
                operation_machine_adj,
                processing_time_matrix,
                precedence_adj
            )

        q_values = q_values.squeeze(0)

        mask_tensor = torch.FloatTensor(action_mask)

        # 非法动作的 Q 值设为极小，避免被选中
        masked_q_values = q_values.clone()
        masked_q_values[mask_tensor == 0] = -1e9

        return torch.argmax(masked_q_values).item()

    def remember(self, state, action, reward, next_state, done, next_action_mask):
        """
        存储经验。
        """

        self.memory.append((
            copy.deepcopy(state),
            action,
            reward,
            copy.deepcopy(next_state),
            done,
            copy.deepcopy(next_action_mask)
        ))

    def batch_graph_states_to_tensors(self, graph_states):
        """
        多个图状态组成 batch tensor。
        """

        operation_features = []
        machine_features = []
        operation_machine_adj = []
        processing_time_matrix = []
        precedence_adj = []

        for graph_state in graph_states:
            operation_features.append(graph_state["operation_features_norm"])
            machine_features.append(graph_state["machine_features_norm"])
            operation_machine_adj.append(graph_state["operation_machine_adj"])
            processing_time_matrix.append(graph_state["processing_time_matrix_norm"])
            precedence_adj.append(graph_state["precedence_adj"])

        operation_features = torch.FloatTensor(
            np.array(operation_features)
        )

        machine_features = torch.FloatTensor(
            np.array(machine_features)
        )

        operation_machine_adj = torch.FloatTensor(
            np.array(operation_machine_adj)
        )

        processing_time_matrix = torch.FloatTensor(
            np.array(processing_time_matrix)
        )

        precedence_adj = torch.FloatTensor(
            np.array(precedence_adj)
        )

        return (
            operation_features,
            machine_features,
            operation_machine_adj,
            processing_time_matrix,
            precedence_adj
        )

    def replay(self):
        """
        带动作掩码的经验回放。
        """

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        next_action_masks = []

        for state, action, reward, next_state, done, next_action_mask in batch:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
            next_action_masks.append(next_action_mask)

        (
            operation_features,
            machine_features,
            operation_machine_adj,
            processing_time_matrix,
            precedence_adj
        ) = self.batch_graph_states_to_tensors(states)

        (
            next_operation_features,
            next_machine_features,
            next_operation_machine_adj,
            next_processing_time_matrix,
            next_precedence_adj
        ) = self.batch_graph_states_to_tensors(next_states)

        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        dones = torch.FloatTensor(dones).unsqueeze(1)

        next_action_masks = torch.FloatTensor(
            np.array(next_action_masks)
        )

        current_q_values = self.model(
            operation_features,
            machine_features,
            operation_machine_adj,
            processing_time_matrix,
            precedence_adj
        ).gather(1, actions)

        with torch.no_grad():

            next_q_values = self.target_model(
                next_operation_features,
                next_machine_features,
                next_operation_machine_adj,
                next_processing_time_matrix,
                next_precedence_adj
            )

            # 下一个状态也要屏蔽非法动作
            next_q_values[next_action_masks == 0] = -1e9

            max_next_q_values = next_q_values.max(1)[0].unsqueeze(1)

            target_q_values = rewards + self.gamma * max_next_q_values * (1 - dones)

        loss = self.loss_fn(
            current_q_values,
            target_q_values
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()