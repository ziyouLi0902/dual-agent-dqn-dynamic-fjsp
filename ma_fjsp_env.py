# ma_fjsp_env.py
# -*- coding: utf-8 -*-

"""
双智能体动态FJSP环境

智能体1：Operation Agent
    负责选择工序选择规则：
    0 -> FIFO
    1 -> SPT
    2 -> EDD
    3 -> MWKR

智能体2：Machine Agent
    负责选择机器选择规则：
    0 -> SPT-Machine：选择加工时间最短的机器
    1 -> EAT：选择最早完成该工序的机器
    2 -> LUM：选择当前负载/可用时间最小的机器
    3 -> RANDOM：随机选择候选机器

动态事件：
    当系统当前时间达到 new_job_arrival_time 后，插入新订单。
"""

import copy
import random

from step_scheduler import (
    get_all_machines,
    calculate_remaining_work
)


class MultiAgentFJSPEnv:
    def __init__(
        self,
        jobs,
        due_dates,
        new_job,
        new_due_dates,
        new_job_arrival_time
    ):
        self.original_jobs = copy.deepcopy(jobs)
        self.original_due_dates = copy.deepcopy(due_dates)

        self.new_job = copy.deepcopy(new_job)
        self.new_due_dates = copy.deepcopy(new_due_dates)
        self.new_job_arrival_time = new_job_arrival_time

        self.operation_rules = ["FIFO", "SPT", "EDD", "MWKR"]
        self.machine_rules = ["SPT_MACHINE", "EAT", "LUM", "RANDOM"]

        self.reset()

    def reset(self):
        """
        初始化环境
        """

        self.jobs = copy.deepcopy(self.original_jobs)
        self.due_dates = copy.deepcopy(self.original_due_dates)

        self.new_job_inserted = False

        self.machines = get_all_machines(self.jobs)

        self.machine_available_time = {machine: 0 for machine in self.machines}
        self.machine_work_time = {machine: 0 for machine in self.machines}

        self.job_available_time = {job_name: 0 for job_name in self.jobs.keys()}
        self.current_op_index = {job_name: 0 for job_name in self.jobs.keys()}

        self.schedule = []
        self.done = False

        self.total_operations = sum(len(operations) for operations in self.jobs.values())

        return self.get_state()

    def get_current_time(self):
        """
        当前系统时间。

        简化处理：
        取所有机器可用时间的最小值。
        当所有机器都推进到某个时间后，动态事件才会触发。
        """
        if len(self.schedule) == 0:
            return 0

        return min(self.machine_available_time.values())

    def try_insert_new_job(self):
        """
        判断是否触发新订单插入
        """

        current_time = self.get_current_time()

        if (not self.new_job_inserted) and current_time >= self.new_job_arrival_time:

            for job_name, operations in self.new_job.items():
                self.jobs[job_name] = copy.deepcopy(operations)
                self.due_dates[job_name] = self.new_due_dates[job_name]

                # 新订单不能早于到达时间开始加工
                self.job_available_time[job_name] = self.new_job_arrival_time
                self.current_op_index[job_name] = 0

            self.new_job_inserted = True

            # 新订单加入后，更新总工序数
            self.total_operations = sum(len(operations) for operations in self.jobs.values())

            # 如果新订单中出现新机器，这里也更新机器集合
            self.machines = get_all_machines(self.jobs)

            for machine in self.machines:
                if machine not in self.machine_available_time:
                    self.machine_available_time[machine] = 0
                if machine not in self.machine_work_time:
                    self.machine_work_time[machine] = 0

            return True

        return False

    def get_available_operations(self):
        """
        获取当前可加工工序集合
        """

        self.try_insert_new_job()

        available_operations = []

        for job_name, operations in self.jobs.items():
            op_index = self.current_op_index[job_name]

            if op_index < len(operations):
                operation_name = f"O{job_name[1]}{op_index + 1}"
                machine_times = operations[op_index]

                available_operations.append({
                    "job": job_name,
                    "op_index": op_index,
                    "operation": operation_name,
                    "machine_times": machine_times
                })

        return available_operations

    def select_operation_by_rule(self, available_operations, operation_action):
        """
        工序智能体根据动作选择工序
        """

        rule = self.operation_rules[operation_action]

        if rule == "FIFO":
            selected_op = available_operations[0]

        elif rule == "SPT":
            selected_op = min(
                available_operations,
                key=lambda op: min(op["machine_times"].values())
            )

        elif rule == "EDD":
            selected_op = min(
                available_operations,
                key=lambda op: self.due_dates[op["job"]]
            )

        elif rule == "MWKR":
            selected_op = max(
                available_operations,
                key=lambda op: calculate_remaining_work(
                    self.jobs,
                    op["job"],
                    op["op_index"]
                )
            )

        else:
            selected_op = available_operations[0]

        return selected_op, rule

    def select_machine_by_rule(self, machine_times, job_name, machine_action):
        """
        机器智能体根据动作选择机器
        """

        rule = self.machine_rules[machine_action]

        candidate_machines = list(machine_times.keys())

        if rule == "SPT_MACHINE":
            # 选择加工时间最短的机器
            selected_machine = min(
                candidate_machines,
                key=lambda machine: machine_times[machine]
            )

        elif rule == "EAT":
            # 选择能最早完成当前工序的机器
            selected_machine = min(
                candidate_machines,
                key=lambda machine: max(
                    self.machine_available_time[machine],
                    self.job_available_time[job_name]
                ) + machine_times[machine]
            )

        elif rule == "LUM":
            # 选择当前累计工作负载最小的候选机器
            selected_machine = min(
                candidate_machines,
                key=lambda machine: self.machine_work_time.get(machine, 0)
            )

        elif rule == "RANDOM":
            selected_machine = random.choice(candidate_machines)

        else:
            selected_machine = min(
                candidate_machines,
                key=lambda machine: machine_times[machine]
            )

        processing_time = machine_times[selected_machine]

        return selected_machine, processing_time, rule

    def calculate_current_makespan(self):
        """
        当前最大完工时间
        """
        if len(self.schedule) == 0:
            return 0
        return max(item["finish_time"] for item in self.schedule)

    def calculate_total_tardiness(self):
        """
        当前总拖期
        """
        total_tardiness = 0

        for job_name, completion_time in self.job_available_time.items():
            total_tardiness += max(0, completion_time - self.due_dates[job_name])

        return total_tardiness

    def calculate_machine_utilization(self):
        """
        当前机器平均利用率
        """
        makespan = self.calculate_current_makespan()

        if makespan == 0:
            return 0

        utilization_list = []

        for machine in self.machines:
            work_time = self.machine_work_time.get(machine, 0)
            utilization_list.append(work_time / makespan)

        if len(utilization_list) == 0:
            return 0

        return sum(utilization_list) / len(utilization_list)

    def get_state(self):
        """
        状态向量

        当前状态仍然采用人工特征向量。
        后续可以升级为图结构状态表示。
        """

        completed_ratio = len(self.schedule) / self.total_operations if self.total_operations > 0 else 0

        max_machine_time = max(self.machine_available_time.values())
        avg_machine_time = sum(self.machine_available_time.values()) / len(self.machine_available_time)

        max_job_time = max(self.job_available_time.values()) if len(self.job_available_time) > 0 else 0

        available_operations = []

        for job_name, operations in self.jobs.items():
            op_index = self.current_op_index[job_name]
            if op_index < len(operations):
                available_operations.append(job_name)

        num_available_operations = len(available_operations)

        tardy_jobs = 0
        for job_name, current_time in self.job_available_time.items():
            if current_time > self.due_dates[job_name]:
                tardy_jobs += 1

        remaining_work_list = []

        for job_name in self.jobs.keys():
            op_index = self.current_op_index[job_name]
            if op_index < len(self.jobs[job_name]):
                remaining_work = calculate_remaining_work(
                    self.jobs,
                    job_name,
                    op_index
                )
                remaining_work_list.append(remaining_work)

        avg_remaining_work = (
            sum(remaining_work_list) / len(remaining_work_list)
            if len(remaining_work_list) > 0 else 0
        )

        dynamic_flag = 1 if self.new_job_inserted else 0

        machine_utilization = self.calculate_machine_utilization()

        state = [
            completed_ratio,
            max_machine_time,
            avg_machine_time,
            max_job_time,
            num_available_operations,
            tardy_jobs,
            avg_remaining_work,
            dynamic_flag,
            machine_utilization
        ]

        return state

    def calculate_reward(self, old_makespan, old_tardiness, new_makespan, new_tardiness):
        """
        双智能体共享全局奖励

        当前奖励仍然主要考虑：
        1. 完成一道工序的基础奖励
        2. makespan增长惩罚
        3. 拖期增长惩罚
        """

        delta_makespan = new_makespan - old_makespan
        delta_tardiness = new_tardiness - old_tardiness

        reward = 1.0 - 0.1 * delta_makespan - 0.5 * delta_tardiness

        return reward

    def step(self, operation_action, machine_action):
        """
        执行一步双智能体调度

        参数：
            operation_action: 工序智能体动作
            machine_action: 机器智能体动作

        返回：
            next_state, reward, done, info
        """

        if self.done:
            return self.get_state(), 0, True, {}

        inserted = self.try_insert_new_job()

        old_makespan = self.calculate_current_makespan()
        old_tardiness = self.calculate_total_tardiness()

        available_operations = self.get_available_operations()

        selected_op, operation_rule = self.select_operation_by_rule(
            available_operations,
            operation_action
        )

        job_name = selected_op["job"]
        operation_name = selected_op["operation"]
        machine_times = selected_op["machine_times"]

        selected_machine, processing_time, machine_rule = self.select_machine_by_rule(
            machine_times,
            job_name,
            machine_action
        )

        start_time = max(
            self.job_available_time[job_name],
            self.machine_available_time[selected_machine]
        )

        finish_time = start_time + processing_time

        # 更新机器状态
        self.machine_available_time[selected_machine] = finish_time
        self.machine_work_time[selected_machine] = (
            self.machine_work_time.get(selected_machine, 0) + processing_time
        )

        # 更新工件状态
        self.job_available_time[job_name] = finish_time
        self.current_op_index[job_name] += 1

        # 保存调度结果
        self.schedule.append({
            "job": job_name,
            "operation": operation_name,
            "machine": selected_machine,
            "processing_time": processing_time,
            "start_time": start_time,
            "finish_time": finish_time,
            "operation_rule": operation_rule,
            "machine_rule": machine_rule,
            "new_job_inserted": inserted
        })

        new_makespan = self.calculate_current_makespan()
        new_tardiness = self.calculate_total_tardiness()

        reward = self.calculate_reward(
            old_makespan,
            old_tardiness,
            new_makespan,
            new_tardiness
        )

        if len(self.schedule) >= self.total_operations:
            self.done = True

        next_state = self.get_state()

        info = {
            "selected_job": job_name,
            "selected_operation": operation_name,
            "selected_machine": selected_machine,
            "processing_time": processing_time,
            "start_time": start_time,
            "finish_time": finish_time,
            "operation_rule": operation_rule,
            "machine_rule": machine_rule,
            "makespan": new_makespan,
            "total_tardiness": new_tardiness,
            "new_job_inserted": inserted
        }

        return next_state, reward, self.done, info