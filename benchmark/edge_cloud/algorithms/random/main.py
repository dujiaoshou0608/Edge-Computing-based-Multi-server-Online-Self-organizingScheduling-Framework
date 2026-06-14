import numpy as np


def get_idx_list(task_list, dataset, delay):
    """
    Random scheduling baseline.

    Tasks are randomly shuffled and then split into edge and cloud task lists.
    The dataset and delay parameters are kept for interface consistency with
    other scheduling algorithms.
    """
    np.random.shuffle(task_list)
    split_index = np.random.randint(1, len(task_list))
    edge_task_list = task_list[:split_index]
    cloud_task_list = task_list[split_index:]
    return edge_task_list, cloud_task_list