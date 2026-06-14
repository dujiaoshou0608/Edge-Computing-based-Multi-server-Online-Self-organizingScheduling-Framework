import math
import numpy as np

resource_n = 4


def get_valid_tasks(task_list, task_undo, edge_server_resource_remain):
    """Return tasks whose resource requirements can be satisfied by the edge server."""
    valid_tasks_index = np.empty((0, 2), int)
    for task_index in task_undo:
        resource_require = np.array(task_list[task_index, :resource_n])
        if np.all(np.greater(edge_server_resource_remain, resource_require)):
            valid_tasks_index = np.append(valid_tasks_index, [[task_index, 0]], axis=0)
    return valid_tasks_index


def get_idx_list(task_list, dataset, delay):
    """
    HRRN scheduling baseline.

    The algorithm selects the feasible task with the highest response ratio
    and assigns all scheduled tasks to edge server 0.
    """
    edge_server_resource_remain = np.array([1, 1, 1, 1], dtype=float)
    
    # Add one column to record task finish time.
    zeros_column = np.zeros((task_list.shape[0], 1))
    task_scheduling = np.hstack((task_list, zeros_column))
    task_scheduling[:, 4] = 0
    
    edge_task_list = np.empty((0, task_list.shape[1]))
    cloud_task_list = np.empty((0, task_list.shape[1]))
    task_undo = list(range(len(task_list)))
    
    now = 0
    while task_undo:
        valid_tasks_index = get_valid_tasks(task_list, task_undo, edge_server_resource_remain)
        
        if valid_tasks_index.size != 0:
            valid_task_indices = valid_tasks_index[:, 0].astype(int)
            valid_tasks = task_list[valid_task_indices]

            # Response ratio = (waiting time + processing time) / processing time.
            valid_tasks_index[:, 1] = (valid_tasks[:, 4] + valid_tasks[:, 5]) / valid_tasks[:, 5]
            sorted_indices = np.argsort(valid_tasks_index[:, 1])[::-1]
            sorted_valid_tasks_index = valid_tasks_index[sorted_indices]
            task_todo_index = int(sorted_valid_tasks_index[0, 0])
            
            task_resource_require = np.array(task_list[task_todo_index, :resource_n])
            edge_server_resource_remain -= task_resource_require
            edge_task_list = np.append(edge_task_list, [task_list[task_todo_index]], axis=0)
            task_undo.remove(task_todo_index)

            task_scheduling[task_todo_index, 6] = now + task_scheduling[task_todo_index, 5]
        else:
            # Advance time to the earliest task completion and release its resources.
            nearest_finish_time = math.inf
            nearest_index = None
            scheduled_indices = [i for i in range(len(task_list)) if i not in task_undo]
            for i in scheduled_indices:
                ft = task_scheduling[i, 6]
                if ft < nearest_finish_time:
                    nearest_finish_time = ft
                    nearest_index = i
            
            if nearest_index is None:
                break
            
            now = nearest_finish_time
            
            return_resource = np.array(task_list[nearest_index, :resource_n])
            edge_server_resource_remain += return_resource
            task_scheduling[nearest_index, 6] = math.inf
    
    # Add server ID for edge tasks.
    if edge_task_list.shape[0] > 0:
        server_ids = np.zeros((edge_task_list.shape[0], 1))
        edge_task_list = np.hstack((edge_task_list, server_ids))
    
    return edge_task_list, cloud_task_list