# graph_state_utils.py
# -*- coding: utf-8 -*-

"""
固定长度图结构状态表示工具

关键改进：
1. 即使新订单 J6 尚未插入，也提前把 J6 的工序节点放入图中；
2. J6 未到达前，is_arrived = 0，is_available = 0；
3. 新订单插入后，is_arrived = 1；
4. graph_state_vector 的长度始终固定，DQN 才能训练；
5. 增加工序-机器加工时间矩阵 processing_time_matrix，
   让端到端 GNN-DQN 能识别不同工序-机器组合的加工时间差异。
"""

import numpy as np


def build_all_jobs_for_graph(env):
    """
    构建用于图状态的完整工件集合。

    注意：
    即使新订单还没有插入，也把 new_job 加进图结构。
    """

    all_jobs = {}

    for job_name, operations in env.jobs.items():
        all_jobs[job_name] = operations

    for job_name, operations in env.new_job.items():
        if job_name not in all_jobs:
            all_jobs[job_name] = operations

    return all_jobs


def build_operation_list(env):
    """
    构建完整工序节点列表。
    包括初始订单和未来可能插入的新订单。
    """

    all_jobs = build_all_jobs_for_graph(env)

    operation_list = []

    for job_name, operations in all_jobs.items():
        for op_index, machine_times in enumerate(operations):

            # 假设 job_name 格式为 J1、J2、J6
            operation_name = f"O{job_name[1]}{op_index + 1}"

            operation_list.append({
                "job": job_name,
                "op_index": op_index,
                "operation": operation_name,
                "machine_times": machine_times
            })

    return operation_list


def build_machine_list(env):
    """
    构建机器节点列表。
    同时扫描初始订单和新订单中的机器。
    """

    machines = set()

    all_jobs = build_all_jobs_for_graph(env)

    for operations in all_jobs.values():
        for operation in operations:
            for machine in operation.keys():
                machines.add(machine)

    return sorted(list(machines))


def calculate_remaining_work_for_job_from_jobs(all_jobs, job_name, current_op_index):
    """
    计算某个工件从当前工序开始的剩余加工量。

    这里用每道剩余工序的最短加工时间近似表示剩余工作量。
    """

    operations = all_jobs[job_name]

    remaining_work = 0

    for op in operations[current_op_index:]:
        remaining_work += min(op.values())

    return remaining_work


def build_operation_features(env, operation_list):
    """
    构建工序节点特征矩阵。

    每个工序节点特征：
    [
        is_completed,        是否已完成
        is_available,        是否当前可加工
        min_processing_time, 最短加工时间
        remaining_work,      当前工件剩余加工量
        due_date,            工件交期
        job_available_time,  工件当前可用时间
        is_new_job,          是否为新插入订单
        is_arrived           工件是否已经到达系统
    ]
    """

    all_jobs = build_all_jobs_for_graph(env)

    features = []

    for op in operation_list:

        job_name = op["job"]
        op_index = op["op_index"]
        machine_times = op["machine_times"]

        is_new_job = 1 if job_name in env.new_job.keys() else 0

        # 判断该工件是否已经进入当前调度系统
        is_arrived = 1 if job_name in env.jobs.keys() else 0

        if is_arrived == 1:
            current_index = env.current_op_index[job_name]
            job_available_time = env.job_available_time[job_name]
            due_date = env.due_dates[job_name]
        else:
            # 新订单未到达前，不允许加工
            current_index = 0
            job_available_time = env.new_job_arrival_time
            due_date = env.new_due_dates[job_name]

        is_completed = 1 if is_arrived == 1 and op_index < current_index else 0
        is_available = 1 if is_arrived == 1 and op_index == current_index else 0

        min_processing_time = min(machine_times.values())

        if is_arrived == 1 and op_index >= current_index:
            remaining_work = calculate_remaining_work_for_job_from_jobs(
                all_jobs,
                job_name,
                op_index
            )
        elif is_arrived == 0:
            remaining_work = calculate_remaining_work_for_job_from_jobs(
                all_jobs,
                job_name,
                op_index
            )
        else:
            remaining_work = 0

        features.append([
            is_completed,
            is_available,
            min_processing_time,
            remaining_work,
            due_date,
            job_available_time,
            is_new_job,
            is_arrived
        ])

    return np.array(features, dtype=float)


def build_machine_features(env, machine_list):
    """
    构建机器节点特征矩阵。

    每台机器特征：
    [
        machine_available_time, 机器可用时间
        machine_work_time,      机器累计工作时间
        utilization,            当前利用率
        is_idle                 当前是否空闲
    ]
    """

    makespan = env.calculate_current_makespan()

    features = []

    for machine in machine_list:

        available_time = env.machine_available_time.get(machine, 0)
        work_time = env.machine_work_time.get(machine, 0)

        utilization = work_time / makespan if makespan > 0 else 0

        current_time = env.get_current_time()
        is_idle = 1 if available_time <= current_time else 0

        features.append([
            available_time,
            work_time,
            utilization,
            is_idle
        ])

    return np.array(features, dtype=float)


def build_operation_machine_adj(operation_list, machine_list):
    """
    构建工序-机器可加工关系矩阵。

    行：工序
    列：机器

    如果工序可以在该机器上加工，则为1，否则为0。
    """

    adj = np.zeros((len(operation_list), len(machine_list)), dtype=float)

    for i, op in enumerate(operation_list):

        machine_times = op["machine_times"]

        for j, machine in enumerate(machine_list):
            if machine in machine_times:
                adj[i][j] = 1

    return adj


def build_processing_time_matrix(operation_list, machine_list):
    """
    构建工序-机器加工时间矩阵。

    行：工序
    列：机器

    如果工序可以在该机器上加工，则填入加工时间；
    如果不能加工，则填入0。

    这个矩阵用于端到端 GNN-DQN：
    让模型判断每个 operation-machine pair 的具体加工时间。
    """

    matrix = np.zeros((len(operation_list), len(machine_list)), dtype=float)

    for i, op in enumerate(operation_list):

        machine_times = op["machine_times"]

        for j, machine in enumerate(machine_list):
            if machine in machine_times:
                matrix[i][j] = machine_times[machine]

    return matrix


def build_precedence_adj(operation_list):
    """
    构建工序前后约束矩阵。

    如果 Oij -> Oi,j+1，则矩阵中对应位置为1。
    """

    n = len(operation_list)
    adj = np.zeros((n, n), dtype=float)

    for i, op_i in enumerate(operation_list):
        for j, op_j in enumerate(operation_list):

            same_job = op_i["job"] == op_j["job"]
            next_operation = op_j["op_index"] == op_i["op_index"] + 1

            if same_job and next_operation:
                adj[i][j] = 1

    return adj


def normalize_array(array):
    """
    简单归一化。

    将矩阵除以自身最大值，避免不同特征尺度差异过大。
    """

    array = np.array(array, dtype=float)

    max_value = np.max(array)

    if max_value == 0:
        return array

    return array / max_value


def build_graph_state(env, normalize=True):
    """
    构建固定长度图结构状态。

    返回：
        graph_state_dict，包括：
        - operation_features
        - machine_features
        - operation_machine_adj
        - processing_time_matrix
        - precedence_adj
        - graph_state_vector
    """

    operation_list = build_operation_list(env)
    machine_list = build_machine_list(env)

    operation_features = build_operation_features(env, operation_list)
    machine_features = build_machine_features(env, machine_list)

    operation_machine_adj = build_operation_machine_adj(
        operation_list,
        machine_list
    )

    processing_time_matrix = build_processing_time_matrix(
        operation_list,
        machine_list
    )

    precedence_adj = build_precedence_adj(operation_list)

    if normalize:
        operation_features_norm = normalize_array(operation_features)
        machine_features_norm = normalize_array(machine_features)
        processing_time_matrix_norm = normalize_array(processing_time_matrix)
    else:
        operation_features_norm = operation_features
        machine_features_norm = machine_features
        processing_time_matrix_norm = processing_time_matrix

    graph_state_vector = np.concatenate([
        operation_features_norm.flatten(),
        machine_features_norm.flatten(),
        operation_machine_adj.flatten(),
        processing_time_matrix_norm.flatten(),
        precedence_adj.flatten()
    ])

    graph_state_dict = {
        "operation_list": operation_list,
        "machine_list": machine_list,

        "operation_features": operation_features,
        "machine_features": machine_features,

        "operation_features_norm": operation_features_norm,
        "machine_features_norm": machine_features_norm,

        "operation_machine_adj": operation_machine_adj,

        "processing_time_matrix": processing_time_matrix,
        "processing_time_matrix_norm": processing_time_matrix_norm,

        "precedence_adj": precedence_adj,

        "graph_state_vector": graph_state_vector
    }

    return graph_state_dict