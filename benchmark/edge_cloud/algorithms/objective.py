# -*- coding: utf-8 -*-
import numpy as np

cpu_idx = 0
io_idx = 1
bandwidth_idx = 2
ram_idx = 3
timestamp_idx = 4
duration_idx = 5
resource_n = 4


class Objective:
    def __init__(
        self,
        running_time,
        avg_completion_time,
        avg_waiting_time,
        load_variance,
        resource_utilization,
        edge_ratio,
        cloud_ratio,
    ):
        self.running_time = float(running_time)
        self.avg_completion_time = float(avg_completion_time)
        self.resource_utilization = float(resource_utilization)
        self.avg_waiting_time = float(avg_waiting_time)
        self.load_variance = float(load_variance)
        self.edge_ratio = float(edge_ratio)
        self.cloud_ratio = float(cloud_ratio)
        self.efficiency = -1.0
        self.reward = self.running_time + self.avg_completion_time

    def set_efficiency(self, efficiency):
        self.efficiency = float(efficiency)


def _as_2d(rows, cols=0):
    if rows is None:
        return np.empty((0, cols), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, cols), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _has_valid_server_id(edge_arr, task_feature_cols, server_m):
    if edge_arr.size == 0:
        return True
    if edge_arr.shape[1] < task_feature_cols + 1:
        return False
    sid = edge_arr[:, task_feature_cols]
    return bool(np.all(np.isfinite(sid)) and np.all(sid >= 0) and np.all(sid < server_m) and np.all(np.abs(sid - np.round(sid)) < 1e-6))


def _normalize_edge_rows(edge_arr, server_m, task_feature_cols):
    """
    Normalize edge-side scheduling results to [task_features..., server_id].

    If an algorithm does not return server_id, a greedy list scheduling rule
    is used to assign edge tasks to the earliest available server.
    """
    if edge_arr.size == 0:
        return np.empty((0, task_feature_cols + 1), dtype=np.float64)

    if _has_valid_server_id(edge_arr, task_feature_cols, server_m):
        return edge_arr[:, : task_feature_cols + 1].astype(np.float64)

    task_part = edge_arr[:, :task_feature_cols].astype(np.float64)
    server_time = np.zeros(server_m, dtype=np.float64)
    out = []
    for row in task_part:
        arrival = max(float(row[timestamp_idx]), 0.0) if row.size > timestamp_idx else 0.0
        effective_time = np.maximum(server_time, arrival)
        sid = int(np.argmin(effective_time))
        duration = max(float(row[duration_idx]), 0.0) if row.size > duration_idx else 0.0
        server_time[sid] = max(server_time[sid], arrival) + duration
        out.append(np.concatenate([row, np.asarray([sid], dtype=np.float64)]))
    return np.asarray(out, dtype=np.float64)


def get_objective(edge_task_list, cloud_task_list, delay, icm_metrics=None, server_m=None, task_feature_cols=None):
    del icm_metrics
    server_m = max(int(server_m or 1), 1)
    edge_raw = _as_2d(edge_task_list)
    cloud_arr = _as_2d(cloud_task_list)

    if task_feature_cols is None:
        if cloud_arr.size > 0:
            task_feature_cols = cloud_arr.shape[1]
        elif edge_raw.size > 0:
            task_feature_cols = max(edge_raw.shape[1] - 1, 6)
        else:
            task_feature_cols = 6
    task_feature_cols = int(task_feature_cols)

    edge_arr = _normalize_edge_rows(edge_raw, server_m, task_feature_cols)
    cloud_arr = cloud_arr[:, :task_feature_cols] if cloud_arr.size > 0 else np.empty((0, task_feature_cols), dtype=np.float64)
    delay = float(delay)

    server_time = np.zeros(server_m, dtype=np.float64)
    server_busy = np.zeros(server_m, dtype=np.float64)
    total_completion = 0.0
    total_waiting = 0.0

    # Execute edge tasks in the order returned by the scheduling algorithm.
    for row in edge_arr:
        sid = int(row[-1])
        if sid < 0 or sid >= server_m:
            continue
        duration = max(float(row[duration_idx]), 0.0)
        arrival = max(float(row[timestamp_idx]), 0.0)
        start = max(server_time[sid], arrival)
        finish = start + duration
        total_completion += finish - arrival
        total_waiting += start - arrival
        server_time[sid] = finish
        server_busy[sid] += duration

    running_time_edge = float(np.max(server_time)) if len(edge_arr) else 0.0

    if cloud_arr.size == 0:
        cloud_count = 0
        cloud_completion = 0.0
        running_time_cloud = 0.0
    else:
        cloud_count = int(len(cloud_arr))
        durations = np.maximum(cloud_arr[:, duration_idx], 0.0)
        arrivals = np.maximum(cloud_arr[:, timestamp_idx], 0.0)
        completion = durations + delay
        cloud_completion = float(np.sum(completion))
        running_time_cloud = float(np.max(arrivals + completion)) if cloud_count else 0.0

    edge_count = int(len(edge_arr))
    total_tasks = edge_count + cloud_count
    avg_completion = (total_completion + cloud_completion) / total_tasks if total_tasks else 0.0
    avg_waiting = total_waiting / total_tasks if total_tasks else 0.0
    running_time = max(running_time_edge, running_time_cloud)

    tasks_per_server = np.zeros(server_m, dtype=np.float64)
    for row in edge_arr:
        sid = int(row[-1])
        if 0 <= sid < server_m:
            tasks_per_server[sid] += 1
    load_variance = float(np.var(tasks_per_server))

    if running_time_edge > 0:
        resource_utilization = float(np.mean(np.clip(server_busy / running_time_edge, 0.0, 1.0)))
    else:
        resource_utilization = 0.0

    edge_ratio = edge_count / total_tasks if total_tasks else 0.0
    cloud_ratio = cloud_count / total_tasks if total_tasks else 0.0

    return Objective(
        running_time=running_time,
        avg_completion_time=avg_completion,
        avg_waiting_time=avg_waiting,
        load_variance=load_variance,
        resource_utilization=resource_utilization,
        edge_ratio=edge_ratio,
        cloud_ratio=cloud_ratio,
    )
