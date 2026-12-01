# gnn_dqn_agent.py
# -*- coding: utf-8 -*-

##轻量版 GNN-DQN 智能体
##负责定义真正的图神经网络 Q 网络

"""
轻量版 GNN-DQN 智能体

特点：
1. 不依赖 torch_geometric；
2. 使用 PyTorch 手写简单图消息传递；
3. 输入不再是展平后的 graph_state_vector；
4. 输入包括：
   - operation_features
   - machine_features
   - operation_machine_adj
   - precedence_adj
5. 输出每个动作的 Q 值。
"""

import random
import copy
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


class SimpleGNNQNetwork(nn.Module):
    """
    简单图神经网络 Q 网络

    图结构：
    1. 工序节点 operation nodes
    2. 机器节点 machine nodes
    3. 工序-机器可加工关系 operation-machine adjacency
    4. 工序前后约束 precedence adjacency
    """

    def __init__(
        self,
        operation_feature_dim,
        machine_feature_dim,
        hidden_dim,
        action_dim
    ):
        super(SimpleGNNQNetwork, self).__init__()

        self.hidden_dim = hidden_dim

        # 工序节点特征编码
        self.operation_encoder = nn.Sequential(
            nn.Linear(operation_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 机器节点特征编码
        self.machine_encoder = nn.Sequential(
            nn.Linear(machine_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 工序消息融合
        self.operation_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 机器消息融合
        self.machine_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 图级特征输出 Q 值
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(
        self,
        operation_features,
        machine_features,
        operation_machine_adj,
        precedence_adj
    ):
        """
        输入维度：
            operation_features:      [batch, num_ops, op_feat_dim]
            machine_features:        [batch, num_machines, machine_feat_dim]
            operation_machine_adj:   [batch, num_ops, num_machines]
            precedence_adj:          [batch, num_ops, num_ops]

        输出：
            q_values: [batch, action_dim]
        """

        op_h = self.operation_encoder(operation_features)
        machine_h = self.machine_encoder(machine_features)

        # 1. 机器 -> 工序消息
        # 每个工序从可加工机器接收消息
        op_machine_degree = operation_machine_adj.sum(dim=2, keepdim=True) + 1e-6
        machine_to_op_msg = torch.bmm(operation_machine_adj, machine_h) / op_machine_degree

        # 2. 前序工序 -> 当前工序消息
        # precedence_adj[i][j] = 1 表示 i -> j
        # 对每个工序 j，接收其前序工序 i 的消息
        pred_adj = precedence_adj.transpose(1, 2)
        pred_degree = pred_adj.sum(dim=2, keepdim=True) + 1e-6
        pred_msg = torch.bmm(pred_adj, op_h) / pred_degree

        # 3. 更新工序节点
        op_input = torch.cat([op_h, machine_to_op_msg, pred_msg], dim=2)
        op_h_updated = self.operation_update(op_input)

        # 4. 工序 -> 机器消息
        machine_degree = operation_machine_adj.transpose(1, 2).sum(dim=2, keepdim=True) + 1e-6
        op_to_machine_msg = torch.bmm(
            operation_machine_adj.transpose(1, 2),
            op_h_updated
        ) / machine_degree

        # 5. 更新机器节点
        machine_input = torch.cat([machine_h, op_to_machine_msg], dim=2)
        machine_h_updated = self.machine_update(machine_input)

        # 6. 图级池化
        graph_op_embedding = op_h_updated.mean(dim=1)
        graph_machine_embedding = machine_h_updated.mean(dim=1)

        graph_embedding = torch.cat(
            [graph_op_embedding, graph_machine_embedding],
            dim=1
        )

        q_values = self.q_head(graph_embedding)

        return q_values


class GNNDQNAgent:
    """
    基于简单GNN的DQN智能体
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
        memory_size=8000,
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

        self.model = SimpleGNNQNetwork(
            operation_feature_dim=operation_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim
        )

        self.target_model = SimpleGNNQNetwork(
            operation_feature_dim=operation_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim
        )

        self.update_target_model()

        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

    def update_target_model(self):
        """
        同步目标网络
        """
        self.target_model.load_state_dict(self.model.state_dict())

    def graph_state_to_tensors(self, graph_state):
        """
        单个图状态转 tensor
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

        precedence_adj = torch.FloatTensor(
            graph_state["precedence_adj"]
        ).unsqueeze(0)

        return (
            operation_features,
            machine_features,
            operation_machine_adj,
            precedence_adj
        )

    def choose_action(self, graph_state):
        """
        epsilon-greedy 选择动作
        """

        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        (
            operation_features,
            machine_features,
            operation_machine_adj,
            precedence_adj
        ) = self.graph_state_to_tensors(graph_state)

        with torch.no_grad():
            q_values = self.model(
                operation_features,
                machine_features,
                operation_machine_adj,
                precedence_adj
            )

        return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        """
        存储经验

        注意：
        这里 state 和 next_state 是 graph_state_dict。
        """
        self.memory.append((
            copy.deepcopy(state),
            action,
            reward,
            copy.deepcopy(next_state),
            done
        ))

    def batch_graph_states_to_tensors(self, graph_states):
        """
        多个图状态组成 batch tensor
        """

        operation_features = []
        machine_features = []
        operation_machine_adj = []
        precedence_adj = []

        for graph_state in graph_states:
            operation_features.append(graph_state["operation_features_norm"])
            machine_features.append(graph_state["machine_features_norm"])
            operation_machine_adj.append(graph_state["operation_machine_adj"])
            precedence_adj.append(graph_state["precedence_adj"])

        operation_features = torch.FloatTensor(np.array(operation_features))
        machine_features = torch.FloatTensor(np.array(machine_features))
        operation_machine_adj = torch.FloatTensor(np.array(operation_machine_adj))
        precedence_adj = torch.FloatTensor(np.array(precedence_adj))

        return (
            operation_features,
            machine_features,
            operation_machine_adj,
            precedence_adj
        )

    def replay(self):
        """
        经验回放训练
        """

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        for state, action, reward, next_state, done in batch:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)

        (
            operation_features,
            machine_features,
            operation_machine_adj,
            precedence_adj
        ) = self.batch_graph_states_to_tensors(states)

        (
            next_operation_features,
            next_machine_features,
            next_operation_machine_adj,
            next_precedence_adj
        ) = self.batch_graph_states_to_tensors(next_states)

        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        dones = torch.FloatTensor(dones).unsqueeze(1)

        current_q_values = self.model(
            operation_features,
            machine_features,
            operation_machine_adj,
            precedence_adj
        ).gather(1, actions)

        with torch.no_grad():
            max_next_q_values = self.target_model(
                next_operation_features,
                next_machine_features,
                next_operation_machine_adj,
                next_precedence_adj
            ).max(1)[0].unsqueeze(1)

            target_q_values = rewards + self.gamma * max_next_q_values * (1 - dones)

        loss = self.loss_fn(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()