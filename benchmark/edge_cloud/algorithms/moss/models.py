import numpy as np


class Task:
    """Task wrapper for [cpu, io, bandwidth, ram, timestamp, duration, ...]."""

    def __init__(self, idx, features):
        self.idx = int(idx)
        self.cpu = float(features[0])
        self.io = float(features[1])
        self.bandwidth = float(features[2])
        self.ram = float(features[3])
        self.timestamp = float(features[4])
        self.duration = float(features[5])
        self.latitude = float(features[6]) if len(features) > 6 else 0.0
        self.longitude = float(features[7]) if len(features) > 7 else 0.0

        self.start_time = 0.0
        self.remaining_time = 0.0
        self.completion_time = 0.0

    def get_resource_vector(self):
        return np.asarray([self.cpu, self.io, self.bandwidth, self.ram], dtype=np.float64)


class Server:
    """Edge server state used during online scheduling."""

    def __init__(self, capacity=None, position=None):
        if capacity is None:
            capacity = [1.0, 1.0, 1.0, 1.0]
        self.capacity = np.asarray(capacity, dtype=np.float64)
        self.position = position
        self.current_usage = np.zeros(4, dtype=np.float64)
        self.running_tasks = []

    def get_utilization(self):
        return np.divide(
            self.current_usage,
            np.maximum(self.capacity, 1e-9),
            out=np.zeros_like(self.current_usage),
            where=self.capacity > 0,
        )

    def can_allocate(self, task, safety_margin=1.0):
        """Check whether the server has enough remaining resources for the task."""
        return bool(np.all(self.current_usage + task.get_resource_vector() <= self.capacity * safety_margin + 1e-9))

    def allocate_task(self, task, current_time):
        self.current_usage += task.get_resource_vector()
        task.remaining_time = max(float(task.duration), 1.0)
        task.start_time = float(current_time)
        self.running_tasks.append(task)

    def update_running_tasks(self):
        completed = []
        for task in self.running_tasks:
            task.remaining_time -= 1.0
            if task.remaining_time <= 0:
                completed.append(task)

        for task in completed:
            self.current_usage = np.maximum(self.current_usage - task.get_resource_vector(), 0.0)
            self.running_tasks.remove(task)

        return completed
