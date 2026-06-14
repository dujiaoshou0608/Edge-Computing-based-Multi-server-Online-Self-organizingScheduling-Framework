import numpy as np


class GameScheduler:
    """
    Resource-pressure-aware game scheduler for edge-server selection.

    The scheduler evaluates candidate edge servers using estimated waiting time,
    completion time, virtual-queue pressure, load balance, urgency, and overload risk.
    """

    def __init__(
        self,
        alpha_delay=1.0,
        beta_trans=0.20,
        omega_wait=1.15,
        gamma_balance=0.55,
        delta_urgency=0.18,
        overload_penalty=25.0,
        top_k=None,
    ):
        self.alpha_delay = float(alpha_delay)
        self.beta_trans = float(beta_trans)
        self.omega_wait = float(omega_wait)
        self.gamma_balance = float(gamma_balance)
        self.delta_urgency = float(delta_urgency)
        self.overload_penalty = float(overload_penalty)
        self.top_k = top_k

    @staticmethod
    def _task_urgency(task, current_time):
        duration = max(float(task.duration), 1.0)
        wait_time = max(float(current_time) - float(task.timestamp), 0.0)
        return min(wait_time / duration, 6.0)

    @staticmethod
    def _server_mean_load(server, task=None):
        usage = server.current_usage.copy()
        if task is not None:
            usage = usage + task.get_resource_vector()
        util = usage / np.maximum(server.capacity, 1e-9)
        return float(np.mean(util))

    @staticmethod
    def _edge_time_estimate(task, sid, server_available_times):
        """Estimate waiting time, completion time, and finish time on an edge server."""
        arrival = max(float(task.timestamp), 0.0)
        start = max(float(server_available_times[int(sid)]), arrival)
        duration = max(float(task.duration), 1.0)
        finish = start + duration
        waiting = start - arrival
        completion = finish - arrival
        return waiting, completion, finish

    def _candidate_servers(
        self,
        task,
        servers,
        virtual_queues,
        adaptive_vs,
        current_time,
        server_available_times,
        server_task_counts=None,
    ):
        valid = []
        loads = [self._server_mean_load(s) for s in servers]
        mean_load = float(np.mean(loads)) if loads else 0.0
        if server_task_counts is None:
            server_task_counts = np.zeros(len(servers), dtype=np.float64)
        mean_count = float(np.mean(server_task_counts)) if len(server_task_counts) else 0.0

        for sid, server in enumerate(servers):
            if not server.can_allocate(task):
                continue
            q = virtual_queues[sid]
            v = max(float(adaptive_vs[sid]), 1e-9)
            resource_pressure = float(np.dot(q, task.get_resource_vector()) / v)
            wait_est, completion_est, _ = self._edge_time_estimate(task, sid, server_available_times)
            balance = (self._server_mean_load(server, task) - mean_load) ** 2
            count_balance = (float(server_task_counts[sid]) + 1.0 - mean_count) ** 2
            score = resource_pressure + 0.30 * wait_est + self.gamma_balance * balance + 0.05 * count_balance + 0.02 * completion_est
            valid.append((sid, score))

        if not valid:
            return []
        if self.top_k is None or self.top_k <= 0 or self.top_k >= len(valid):
            return [sid for sid, _ in valid]
        valid.sort(key=lambda x: x[1])
        return [sid for sid, _ in valid[: self.top_k]]

    def compute_cost(
        self,
        task,
        sid,
        servers,
        cpu_alloc,
        virtual_queues,
        adaptive_vs,
        current_time,
        mean_load,
        server_available_times,
        server_task_counts=None,
    ):
        server = servers[int(sid)]
        cpu_alloc = max(float(cpu_alloc), 1e-6)

        wait_est, edge_completion, _ = self._edge_time_estimate(task, sid, server_available_times)
        duration = max(float(task.duration), 1.0)

        resource_slowdown = max(float(task.cpu), 1e-6) / cpu_alloc
        compute_delay = duration * min(max(resource_slowdown, 0.75), 2.0)
        trans_delay = float(task.bandwidth) / max(float(server.capacity[2]), 1e-6)

        q = virtual_queues[int(sid)]
        v = max(float(adaptive_vs[int(sid)]), 1e-9)
        queue_penalty = float(np.dot(q, task.get_resource_vector()) / v)

        load_after = self._server_mean_load(server, task)
        balance_penalty = (load_after - mean_load) ** 2
        if server_task_counts is not None and len(server_task_counts) > 0:
            mean_count = float(np.mean(server_task_counts))
            balance_penalty += 0.15 * (float(server_task_counts[int(sid)]) + 1.0 - mean_count) ** 2

        urgency_penalty = self._task_urgency(task, current_time) / np.sqrt(duration + 1.0)

        future_util = (server.current_usage + task.get_resource_vector()) / np.maximum(server.capacity, 1e-9)
        overload = float(np.sum(np.maximum(future_util - 1.0, 0.0)))

        cost = (
            self.alpha_delay * compute_delay
            + self.omega_wait * wait_est
            + self.beta_trans * trans_delay
            + queue_penalty
            + self.gamma_balance * balance_penalty
            + self.delta_urgency * urgency_penalty
            + self.overload_penalty * overload
        )
        return float(cost), float(edge_completion)

    def best_response(
        self,
        task,
        servers,
        cpu_alloc_map,
        virtual_queues,
        adaptive_vs,
        current_time,
        server_available_times,
        server_task_counts=None,
    ):
        best_server = None
        best_cost = float("inf")
        best_completion = float("inf")

        current_loads = [self._server_mean_load(s) for s in servers]
        mean_load = float(np.mean(current_loads)) if current_loads else 0.0
        candidate_sids = self._candidate_servers(
            task,
            servers,
            virtual_queues,
            adaptive_vs,
            current_time,
            server_available_times,
            server_task_counts=server_task_counts,
        )

        for sid in candidate_sids:
            cpu_alloc = cpu_alloc_map.get((sid, task.idx), max(float(task.cpu), 1e-3))
            cost, edge_completion = self.compute_cost(
                task=task,
                sid=sid,
                servers=servers,
                cpu_alloc=cpu_alloc,
                virtual_queues=virtual_queues,
                adaptive_vs=adaptive_vs,
                current_time=current_time,
                mean_load=mean_load,
                server_available_times=server_available_times,
                server_task_counts=server_task_counts,
            )
            if cost < best_cost or (abs(cost - best_cost) < 1e-9 and edge_completion < best_completion):
                best_cost = cost
                best_completion = edge_completion
                best_server = sid

        return best_server, best_cost, best_completion
