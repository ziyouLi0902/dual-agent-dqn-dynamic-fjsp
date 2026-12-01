# 双智能体 DQN 动态 FJSP（Dynamic Flexible Job-Shop Scheduling）

动态柔性作业车间调度研究原型。合成实例含 4 台机器和 5 个初始订单，仿真时间达到 10 后加入第 6 个订单。完整调度包含 21 道工序。

## 实验入口

| 入口 | 方法 |
|---|---|
| `train_ma_dqn.py` | 两个 DQN 智能体分别选择工序规则与机器规则 |
| `train_ma_graph_dqn.py` | 将图特征展平后输入双智能体 DQN |
| `train_ma_gnn_dqn.py` | 双智能体使用 GNN 图表示 |
| `train_end2end_gnn_dqn.py` | 单个端到端 GNN-DQN 学习工序与机器的联合动作，动作掩码屏蔽不可行分配 |
| `run_end2end_multi_seed.py` | 重复训练端到端模型并汇总最大完工时间、总拖期、奖励和调度长度 |

`data_dynamic.py` 提供合成订单和交期。`graph_state_utils.py` 组织工序节点、设备节点、可加工关系和工序前序约束。

## 快速检查

本地检查使用 Python 3.9 与 CPU 版 PyTorch 2.8.0。

```sh
python -m pip install -r requirements.txt
python test_graph_state.py
python test_end2end_env.py
```

端到端训练默认运行 2,500 轮，并显示训练曲线和甘特图。多种子实验使用原脚本的 1,500 轮设置，并会重新写出结果 CSV。

```sh
python train_end2end_gnn_dqn.py
python run_end2end_multi_seed.py
```

本仓库保留压缩包附带的 [历史实验 CSV](end2end_gnn_dqn_multi_seed_results.csv)。它记录 3 个随机种子、每次 1,500 轮训练的结果。发布前核对了两套环境检查脚本，并用两轮端到端训练做了运行检查，确认 21 道工序完成且同一设备上的工序没有重叠。
