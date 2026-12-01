# plot_gantt.py
# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt


def plot_gantt_chart(schedule):
    """
    绘制FJSP甘特图
    """

    machines = sorted(list(set(item["machine"] for item in schedule)))

    machine_to_y = {machine: index for index, machine in enumerate(machines)}

    plt.figure(figsize=(10, 5))

    for item in schedule:
        machine = item["machine"]
        start = item["start_time"]
        duration = item["finish_time"] - item["start_time"]
        y = machine_to_y[machine]

        plt.barh(y, duration, left=start, height=0.4)

        plt.text(
            start + duration / 2,
            y,
            f"{item['job']}-{item['operation']}",
            ha="center",
            va="center",
            color="white",
            fontsize=9
        )

    plt.yticks(range(len(machines)), machines)
    plt.xlabel("Time")
    plt.ylabel("Machine")
    plt.title("FJSP Gantt Chart")
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()