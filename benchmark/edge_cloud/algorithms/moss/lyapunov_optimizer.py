import numpy as np


class LyapunovOptimizer:
    """
    Server-level Lyapunov optimizer with multi-resource virtual queues.

    Each edge server maintains virtual queues for CPU, I/O, bandwidth, and RAM.
    The adaptive V value is adjusted according to the current queue pressure.
    """

    def __init__(
        self,
        n_servers,
        resource_dim=4,
        target_utilization=0.72,
        v_min=0.30,
        v_max=6.0,
        lambda_v=1.0,
        queue_decay=0.02,
        max_queue=60.0,
    ):
        self.n_servers = int(n_servers)
        self.resource_dim = int(resource_dim)
        self.target_utilization = float(target_utilization)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.lambda_v = float(lambda_v)
        self.queue_decay = float(queue_decay)
        self.max_queue = float(max_queue)
        self.virtual_queues = np.zeros((self.n_servers, self.resource_dim), dtype=np.float64)

    def update_queue(self, sid, resource_usage):
        usage = np.asarray(resource_usage, dtype=np.float64)[: self.resource_dim]
        usage = np.nan_to_num(usage, nan=0.0, posinf=1.0, neginf=0.0)
        deviation = usage - self.target_utilization
        old_q = self.virtual_queues[int(sid)]
        new_q = (1.0 - self.queue_decay) * old_q + deviation
        self.virtual_queues[int(sid)] = np.clip(np.maximum(new_q, 0.0), 0.0, self.max_queue)

    def update_all(self, resource_usage_matrix):
        for sid, usage in enumerate(resource_usage_matrix):
            self.update_queue(sid, usage)

    def update_with_assignment(self, sid, resource_vector, scale=0.15):
        """Inject a small amount of projected resource pressure after an assignment."""
        sid = int(sid)
        r = np.asarray(resource_vector, dtype=np.float64)[: self.resource_dim]
        projected = np.maximum(r - self.target_utilization / max(self.n_servers, 1), 0.0)
        self.virtual_queues[sid] = np.clip(
            self.virtual_queues[sid] + float(scale) * projected,
            0.0,
            self.max_queue,
        )

    def get_queue(self, sid):
        return self.virtual_queues[int(sid)]

    def get_pressure(self, sid):
        q = self.get_queue(sid)
        return float(np.linalg.norm(q) / max(np.sqrt(self.resource_dim), 1e-9))

    def get_adaptive_v(self, sid):
        pressure = self.get_pressure(sid)
        return float(self.v_min + (self.v_max - self.v_min) * np.exp(-self.lambda_v * pressure))

    def get_all_adaptive_v(self):
        return np.asarray([self.get_adaptive_v(sid) for sid in range(self.n_servers)], dtype=np.float64)

    def compute_queue_penalty(self, sid, resource_vector):
        q = self.get_queue(sid)
        r = np.asarray(resource_vector, dtype=np.float64)[: self.resource_dim]
        v = self.get_adaptive_v(sid)
        return float(np.dot(q, r) / max(v, 1e-9))
