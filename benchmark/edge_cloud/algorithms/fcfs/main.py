import numpy as np


def get_idx_list(task_list, dataset, delay):
    """
    FCFS scheduling baseline.

    Tasks are assigned to edge server 0 in their original input order.
    The dataset and delay parameters are kept for interface consistency
    with other scheduling algorithms.
    """
    edge_task_list = []
    cloud_task_list = []

    for task in task_list:
        task_with_server = list(task) + [0]
        edge_task_list.append(task_with_server)

    return edge_task_list, cloud_task_list