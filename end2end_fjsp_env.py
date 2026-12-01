##端到端调度环境
# end2end_fjsp_env.py
# -*- coding: utf-8 -*-

"""
端到端动态FJSP环境

核心变化：
1. 不再选择 FIFO / SPT / EDD / MWKR 等调度规则；
2. 动作直接表示一个“工序-机器”组合；
3. 智能体直接决定：当前加工哪道工序，以及在哪台机器上加工；
4. 使用 action mask 屏蔽不可行动作。

本版本修正：
1. get_current_time() 使用 max(machine_available_time)，避免新订单无法插入；
2. 增加新订单事件 pending 标记，避免 get_action_mask 提前插入后 step 中显示 False；
3. 增强 get_action_mask()，防止出现没有合法动作导致训练中断。
"""

import copy
import numpy as np

from graph_state_utils import (
    build_all_jobs_for_graph,
    build_operation_list,
    build_machine_list,
    build_graph_state
)


class End2EndFJSPEnv:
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

        # 用完整工件集合构建固定动作空间
        self.all_jobs_for_graph = None
        self.operation_list = None
        self.machine_list = None
        self.action_list = None

        self.reset()

    def reset(self):
        """
        初始化环境
        """

        self.jobs = copy.deepcopy(self.original_jobs)
        self.due_dates = copy.deepcopy(self.original_due_dates)

        self.new_job_inserted = False

        # 这个变量用于记录“新订单刚刚插入”这个事件
        # 因为 get_action_mask() 可能会先触发插入，step() 里需要继续识别该事件
        self.new_job_insert_event_pending = False

        # 构建固定图结构和固定动作空间
        self.all_jobs_for_graph = build_all_jobs_for_graph(self)
        self.operation_list = build_operation_list(self)
        self.machine_list = build_machine_list(self)

        self.action_list = self.build_action_list()

        self.machines = self.machine_list

        self.machine_available_time = {machine: 0 for machine in self.machines}
        self.machine_work_time = {machine: 0 for machine in self.machines}

        self.job_available_time = {job_name: 0 for job_name in self.jobs.keys()}
        self.current_op_index = {job_name: 0 for job_name in self.jobs.keys()}

        self.schedule = []
        self.done = False

        # 总工序数包括初始订单和新订单
        self.total_operations = sum(
            len(operations) for operations in self.all_jobs_for_graph.values()
        )

        return self.get_graph_state()

    def build_action_list(self):
        """
        构建固定动作空间。

        每个动作是一个 operation-machine pair。
        例如：
            action 0: O11-M1
            action 1: O11-M2
            ...
        """

        action_list = []

        for op_index, operation in enumerate(self.operation_list):
            for machine_index, machine in enumerate(self.machine_list):
                action_list.append({
                    "op_global_index": op_index,
                    "machine_index": machine_index,
                    "job": operation["job"],
                    "op_index": operation["op_index"],
                    "operation": operation["operation"],
                    "machine": machine
                })

        return action_list

    def get_action_dim(self):
        """
        动作空间大小
        """
        return len(self.action_list)

    def get_current_time(self):
        """
        当前系统时间。

        这里使用 max(machine_available_time)，而不是 min。

        原因：
        如果使用 min，某台机器长期空闲时，当前时间可能一直很小，
        导致新订单 J6 永远不能插入，最后出现 action_mask 全为 0。
        """

        if len(self.schedule) == 0:
            return 0

        return max(self.machine_available_time.values())

    def has_unfinished_arrived_jobs(self):
        """
        判断当前已经到达系统的工件中，是否还有未完成工序。
        """

        for job_name, operations in self.jobs.items():
            current_index = self.current_op_index.get(job_name, 0)

            if current_index < len(operations):
                return True

        return False

    def insert_new_job(self):
        """
        执行新订单插入。
        """

        if self.new_job_inserted:
            return False

        for job_name, operations in self.new_job.items():
            self.jobs[job_name] = copy.deepcopy(operations)
            self.due_dates[job_name] = self.new_due_dates[job_name]

            # 新订单不能早于到达时间开始加工
            self.job_available_time[job_name] = self.new_job_arrival_time
            self.current_op_index[job_name] = 0

        self.new_job_inserted = True
        self.new_job_insert_event_pending = True

        return True

    def try_insert_new_job(self):
        """
        判断是否插入新订单。

        触发条件：
        当前系统时间 >= 新订单到达时间。
        """

        current_time = self.get_current_time()

        if (not self.new_job_inserted) and current_time >= self.new_job_arrival_time:
            return self.insert_new_job()

        return False

    def get_graph_state(self):
        """
        获取当前图结构状态
        """
        return build_graph_state(self)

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

    def build_action_mask_without_insert(self):
        """
        不触发新订单插入，仅根据当前 jobs 构造动作掩码。
        """

        mask = np.zeros(len(self.action_list), dtype=float)

        for action_id, action in enumerate(self.action_list):

            job_name = action["job"]
            op_index = action["op_index"]
            machine = action["machine"]

            # 1. 工件必须已经到达系统
            if job_name not in self.jobs:
                continue

            # 2. 当前工序必须正好是该工件下一道待加工工序
            if self.current_op_index[job_name] != op_index:
                continue

            # 3. 该工序必须可以在该机器上加工
            machine_times = self.jobs[job_name][op_index]

            if machine not in machine_times:
                continue

            mask[action_id] = 1

        return mask

    def get_action_mask(self):
        """
        获取动作掩码。

        mask[i] = 1 表示动作 i 当前可执行；
        mask[i] = 0 表示动作 i 当前不可执行。
        """

        # 先尝试根据当前时间插入新订单
        self.try_insert_new_job()

        mask = self.build_action_mask_without_insert()

        # 保险机制：
        # 如果没有合法动作，且新订单还没有插入，
        # 说明初始订单可能已经排完，但是系统时间判断没有触发插入。
        # 此时强制插入新订单，避免训练中断。
        if mask.sum() == 0 and not self.new_job_inserted:
            if not self.has_unfinished_arrived_jobs():
                self.insert_new_job()
                mask = self.build_action_mask_without_insert()

        return mask

    def calculate_reward(self, old_makespan, old_tardiness, new_makespan, new_tardiness):
        """
        奖励函数
        """

        delta_makespan = new_makespan - old_makespan
        delta_tardiness = new_tardiness - old_tardiness

        reward = 1.0 - 0.1 * delta_makespan - 0.5 * delta_tardiness

        return reward

    def step(self, action_id):
        """
        执行一个端到端动作。

        action_id 对应某个“工序-机器”组合。
        """

        if self.done:
            return self.get_graph_state(), 0, True, {}

        # 先尝试插入新订单
        inserted_now = self.try_insert_new_job()

        # 再获取动作掩码
        action_mask = self.get_action_mask()

        # 如果 get_action_mask() 里触发了插单，这里也要识别出来
        inserted = inserted_now or self.new_job_insert_event_pending

        # 如果没有任何合法动作，说明环境确实异常，直接结束并给惩罚
        if action_mask.sum() == 0:
            self.done = True
            reward = -10

            info = {
                "invalid_action": True,
                "no_valid_action": True,
                "new_job_inserted": inserted,
                "message": "当前没有合法动作，环境提前终止。"
            }

            self.new_job_insert_event_pending = False

            return self.get_graph_state(), reward, self.done, info

        # 如果动作编号越界，也视为非法动作
        if action_id < 0 or action_id >= len(self.action_list):
            reward = -10

            info = {
                "invalid_action": True,
                "no_valid_action": False,
                "new_job_inserted": inserted,
                "message": "动作编号越界。"
            }

            self.new_job_insert_event_pending = False

            return self.get_graph_state(), reward, self.done, info

        # 如果动作非法，给较大惩罚，但不结束环境
        if action_mask[action_id] == 0:
            reward = -10

            info = {
                "invalid_action": True,
                "no_valid_action": False,
                "new_job_inserted": inserted,
                "message": "选择了非法动作。"
            }

            self.new_job_insert_event_pending = False

            return self.get_graph_state(), reward, self.done, info

        action = self.action_list[action_id]

        job_name = action["job"]
        op_index = action["op_index"]
        operation_name = action["operation"]
        selected_machine = action["machine"]

        machine_times = self.jobs[job_name][op_index]
        processing_time = machine_times[selected_machine]

        old_makespan = self.calculate_current_makespan()
        old_tardiness = self.calculate_total_tardiness()

        start_time = max(
            self.job_available_time[job_name],
            self.machine_available_time[selected_machine]
        )

        finish_time = start_time + processing_time

        # 更新机器状态
        self.machine_available_time[selected_machine] = finish_time
        self.machine_work_time[selected_machine] += processing_time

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
            "action_id": action_id,
            "new_job_inserted": inserted
        })

        # 插入事件已经被当前 step 消耗
        self.new_job_insert_event_pending = False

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

            # 终局奖励：
            # 目的是强化最终调度质量，让智能体更重视最终 Cmax 和总拖期。
            #
            # Cmax 越小，奖励越高；
            # 拖期越大，惩罚越重。
            terminal_reward = 20.0 - 0.5 * new_makespan - 1.0 * new_tardiness

            reward += terminal_reward

        next_state = self.get_graph_state()

        info = {
            "invalid_action": False,
            "no_valid_action": False,
            "selected_job": job_name,
            "selected_operation": operation_name,
            "selected_machine": selected_machine,
            "processing_time": processing_time,
            "start_time": start_time,
            "finish_time": finish_time,
            "makespan": new_makespan,
            "total_tardiness": new_tardiness,
            "new_job_inserted": inserted,
            "action_id": action_id
        }

        return next_state, reward, self.done, info