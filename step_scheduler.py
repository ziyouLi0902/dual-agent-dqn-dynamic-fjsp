# step_scheduler.py
# -*- coding: utf-8 -*-

"""
逐步调度版本FJSP调度器

核心思想：
每一步从“当前可加工工序集合”中选择一道工序进行调度。
这比之前“一个工件排完再排下一个工件”的方式更接近真实FJSP调度过程。
"""


def get_all_machines(jobs):
    """
    从jobs数据中提取所有机器
    """
    machines = set()

    for operations in jobs.values():
        for operation in operations:
            for machine in operation.keys():
                machines.add(machine)

    return sorted(list(machines))


def calculate_remaining_work(jobs, job_name, current_op_index):
    """
    计算某个工件从当前工序开始的剩余加工量
    用每道剩余工序的最短加工时间估算
    """
    remaining_work = 0

    operations = jobs[job_name]

    for op in operations[current_op_index:]:
        remaining_work += min(op.values())

    return remaining_work


def select_operation(available_operations, jobs, rule="SPT", due_dates=None):
    """
    从当前可加工工序集合中选择一道工序

    available_operations中的元素格式：
    {
        "job": "J1",
        "op_index": 0,
        "operation": "O11",
        "machine_times": {"M1": 6, "M2": 8}
    }
    """

    if rule == "FIFO":
        # 先到先服务：直接选择列表中的第一个
        return available_operations[0]

    elif rule == "SPT":
        # 选择最短加工时间最小的工序
        return min(
            available_operations,
            key=lambda op: min(op["machine_times"].values())
        )

    elif rule == "EDD":
        # 选择交期最早的工件对应的工序
        if due_dates is None:
            raise ValueError("使用EDD规则时必须提供 due_dates")

        return min(
            available_operations,
            key=lambda op: due_dates[op["job"]]
        )

    elif rule == "MWKR":
        # 选择剩余加工量最大的工件对应的工序
        return max(
            available_operations,
            key=lambda op: calculate_remaining_work(
                jobs,
                op["job"],
                op["op_index"]
            )
        )

    else:
        # 默认使用SPT
        return min(
            available_operations,
            key=lambda op: min(op["machine_times"].values())
        )


def select_machine(machine_times, machine_available_time, job_available_time, rule="SPT"):
    """
    为选中的工序选择机器

    当前先采用简单策略：
    SPT：选择加工时间最短的机器
    EAT：选择能够最早完成该工序的机器
    FIFO：选择第一台可选机器
    """

    if rule == "FIFO":
        selected_machine = list(machine_times.keys())[0]

    elif rule == "EAT":
        # Earliest Available Time / Earliest Completion
        # 选择完成时间最早的机器
        selected_machine = min(
            machine_times.keys(),
            key=lambda machine: max(machine_available_time[machine], job_available_time)
            + machine_times[machine]
        )

    else:
        # 默认选择加工时间最短的机器
        selected_machine = min(machine_times, key=machine_times.get)

    processing_time = machine_times[selected_machine]

    return selected_machine, processing_time


def step_schedule_by_rule(jobs, rule="SPT", due_dates=None, machine_rule="EAT"):
    """
    逐步调度FJSP

    参数：
        jobs: FJSP实例数据
        rule: 工序选择规则，FIFO / SPT / EDD / MWKR
        due_dates: 工件交期
        machine_rule: 机器选择规则，SPT / EAT / FIFO

    返回：
        schedule: 调度结果列表
    """

    machines = get_all_machines(jobs)

    # 机器可用时间
    machine_available_time = {machine: 0 for machine in machines}

    # 工件可用时间，也就是该工件上一道工序完成时间
    job_available_time = {job_name: 0 for job_name in jobs.keys()}

    # 每个工件当前应该加工的工序编号
    current_op_index = {job_name: 0 for job_name in jobs.keys()}

    # 总工序数
    total_operations = sum(len(operations) for operations in jobs.values())

    # 调度结果
    schedule = []

    while len(schedule) < total_operations:

        # 1. 生成当前可加工工序集合
        available_operations = []

        for job_name, operations in jobs.items():
            op_index = current_op_index[job_name]

            # 如果该工件还有未加工工序，则当前工序可加工
            if op_index < len(operations):
                operation_name = f"O{job_name[1]}{op_index + 1}"
                machine_times = operations[op_index]

                available_operations.append({
                    "job": job_name,
                    "op_index": op_index,
                    "operation": operation_name,
                    "machine_times": machine_times
                })

        # 2. 根据规则选择一道工序
        selected_op = select_operation(
            available_operations,
            jobs,
            rule=rule,
            due_dates=due_dates
        )

        job_name = selected_op["job"]
        op_index = selected_op["op_index"]
        operation_name = selected_op["operation"]
        machine_times = selected_op["machine_times"]

        # 3. 为该工序选择机器
        selected_machine, processing_time = select_machine(
            machine_times,
            machine_available_time,
            job_available_time[job_name],
            rule=machine_rule
        )

        # 4. 计算开始时间和完成时间
        start_time = max(
            job_available_time[job_name],
            machine_available_time[selected_machine]
        )

        finish_time = start_time + processing_time

        # 5. 更新状态
        machine_available_time[selected_machine] = finish_time
        job_available_time[job_name] = finish_time
        current_op_index[job_name] += 1

        # 6. 保存调度结果
        schedule.append({
            "job": job_name,
            "operation": operation_name,
            "machine": selected_machine,
            "processing_time": processing_time,
            "start_time": start_time,
            "finish_time": finish_time,
            "rule": rule,
            "machine_rule": machine_rule
        })

    return schedule


def calculate_makespan(schedule):
    """
    计算最大完工时间 Cmax
    """
    return max(item["finish_time"] for item in schedule)


def calculate_total_tardiness(schedule, due_dates):
    """
    计算总拖期
    """
    job_completion_time = {}

    for item in schedule:
        job = item["job"]
        job_completion_time[job] = max(
            job_completion_time.get(job, 0),
            item["finish_time"]
        )

    total_tardiness = 0

    for job, completion_time in job_completion_time.items():
        total_tardiness += max(0, completion_time - due_dates[job])

    return total_tardiness


def calculate_machine_utilization(schedule):
    """
    计算机器平均利用率
    """
    makespan = calculate_makespan(schedule)

    machine_work_time = {}

    for item in schedule:
        machine = item["machine"]
        processing_time = item["processing_time"]
        machine_work_time[machine] = machine_work_time.get(machine, 0) + processing_time

    utilization_list = []

    for machine, work_time in machine_work_time.items():
        utilization_list.append(work_time / makespan)

    return sum(utilization_list) / len(utilization_list)