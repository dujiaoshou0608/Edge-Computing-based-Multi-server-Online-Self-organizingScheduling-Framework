import numpy as np


class ResourceAllocator:
    """
    Closed-form CPU allocator with waiting, pressure, and short-task weighting.

    f_m = F_s * sqrt(w_m * c_m) / sum_j sqrt(w_j * c_j)
    """

    def __init__(self, theta_wait=0.45, theta_pressure=0.18, theta_short=0.22):
        self.theta_wait = float(theta_wait)
        self.theta_pressure = float(theta_pressure)
        self.theta_short = float(theta_short)

    def _priority_weight(self, task, current_time, queue=None):
        duration = max(float(task.duration), 1.0)
        wait_time = max(float(current_time) - float(task.timestamp), 0.0)
        wait_risk = min(wait_time / duration, 6.0)
        short_task_bonus = 1.0 / np.sqrt(duration + 1.0)

        pressure_risk = 0.0
        if queue is not None:
            q = np.asarray(queue, dtype=np.float64)
            q_norm = np.linalg.norm(q) + 1e-9
            pressure_risk = float(np.dot(q, task.get_resource_vector()) / q_norm)
            pressure_risk = max(0.0, min(pressure_risk, 6.0))

        weight = 1.0
        weight += self.theta_wait * wait_risk
        weight += self.theta_pressure * pressure_risk
        weight += self.theta_short * short_task_bonus
        return max(weight, 1e-6)

    def optimize(self, tasks, capacity, current_time=0, queue=None):
        if len(tasks) == 0:
            return {}

        total_cpu = float(capacity[0])
        if total_cpu <= 0:
            return {task.idx: 1e-6 for task in tasks}

        weights = []
        for task in tasks:
            c_m = max(float(task.cpu), 1e-6)
            w_m = self._priority_weight(task, current_time=current_time, queue=queue)
            weights.append(np.sqrt(w_m * c_m))

        weights = np.asarray(weights, dtype=np.float64)
        sum_weights = float(np.sum(weights))
        if sum_weights <= 0:
            return {task.idx: total_cpu / len(tasks) for task in tasks}

        allocation = total_cpu * weights / sum_weights
        allocation = np.maximum(allocation, 1e-6)
        return {task.idx: float(allocation[i]) for i, task in enumerate(tasks)}
