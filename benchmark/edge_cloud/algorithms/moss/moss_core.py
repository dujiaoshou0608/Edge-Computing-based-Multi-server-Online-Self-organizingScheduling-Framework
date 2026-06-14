import os
import numpy as np

from .models import Task, Server
from .lyapunov_optimizer import LyapunovOptimizer
from .game_scheduler import GameScheduler
from .resource_allocator import ResourceAllocator


class MOSSOptimizer:
    """
    MOSS optimizer for online edge-cloud task scheduling.

    The optimizer combines Lyapunov-based virtual queues, game-based server
    selection, closed-form resource allocation, and cloud-edge gating.
    """

    def __init__(
        self,
        dataset="default",
        n_servers=1,
        cloud_delay=5,
        max_time=10000,
        target_utilization=0.72,
        v_min=0.30,
        v_max=6.0,
        lambda_v=1.0,
        top_k=None,
        cloud_gate_ratio=1.08,
        cloud_gate_ratio_over_target=0.92,
        target_edge_ratio=0.68,
        min_edge_ratio=0.45,
        cloud_delay_weight=1.0,
    ):
        self.dataset = dataset
        self.n_servers = int(n_servers)
        self.cloud_delay = float(cloud_delay)
        self.max_time = int(max_time)
        self.cloud_gate_ratio = float(cloud_gate_ratio)
        self.cloud_gate_ratio_over_target = float(cloud_gate_ratio_over_target)
        self.target_edge_ratio = float(target_edge_ratio)
        self.min_edge_ratio = float(min_edge_ratio)
        self.cloud_delay_weight = float(cloud_delay_weight)

        if top_k is None:
            if self.n_servers <= 10:
                top_k = self.n_servers
            else:
                top_k = min(8, max(3, int(np.sqrt(self.n_servers))))

        self.lyapunov = LyapunovOptimizer(
            n_servers=self.n_servers,
            target_utilization=target_utilization,
            v_min=v_min,
            v_max=v_max,
            lambda_v=lambda_v,
        )
        self.resource_allocator = ResourceAllocator()
        self.servers = [Server([1.0, 1.0, 1.0, 1.0]) for _ in range(self.n_servers)]
        self.scheduler = GameScheduler(top_k=top_k)

        # Estimated server availability used during list scheduling.
        self.server_available_time = np.zeros(self.n_servers, dtype=np.float64)
        self.server_task_counts = np.zeros(self.n_servers, dtype=np.float64)
        self.decided_total = 0
        self.decided_edge = 0

    @staticmethod
    def _urgency_key(task, current_time):
        duration = max(float(task.duration), 1.0)
        wait_time = max(float(current_time) - float(task.timestamp), 0.0)
        return -(wait_time / duration + 0.50 / np.sqrt(duration + 1.0))

    def _cloud_completion(self, task):
        return max(float(task.duration), 1.0) + self.cloud_delay_weight * self.cloud_delay

    def _current_edge_ratio(self):
        if self.decided_total <= 0:
            return 0.0
        return float(self.decided_edge / self.decided_total)

    def _cloud_gate_threshold(self):
        """Adjust the cloud-gate threshold according to the current edge ratio."""
        ratio = self._current_edge_ratio()
        if ratio > self.target_edge_ratio:
            return self.cloud_gate_ratio_over_target
        if ratio < self.min_edge_ratio:
            return max(self.cloud_gate_ratio, 1.25)
        return self.cloud_gate_ratio

    def _should_cloud(self, task, best_server, best_cost, edge_completion):
        if best_server is None or not np.isfinite(edge_completion):
            return True
        cloud_completion = self._cloud_completion(task)
        gate = self._cloud_gate_threshold()

        # Offload to the cloud when the estimated edge completion time is not advantageous.
        if edge_completion > gate * cloud_completion:
            return True

        if self._current_edge_ratio() > self.target_edge_ratio and best_cost > 1.35 * cloud_completion:
            return True

        return False

    def _jump_time_if_idle(self, time, waiting):
        if not waiting:
            return time
        if any(s.running_tasks for s in self.servers):
            return time
        next_ts = min(t.timestamp for t in waiting)
        return max(time, int(next_ts))

    def _planned_state(self, arrived, assignment):
        """Build temporary server availability and task-count estimates."""
        planned_time = self.server_available_time.copy()
        planned_counts = self.server_task_counts.copy()
        for task in sorted(arrived, key=lambda t: (float(t.timestamp), t.idx)):
            sid = assignment.get(task.idx)
            if sid == "cloud" or sid is None:
                continue
            sid = int(sid)
            start = max(planned_time[sid], max(float(task.timestamp), 0.0))
            planned_time[sid] = start + max(float(task.duration), 1.0)
            planned_counts[sid] += 1.0
        return planned_time, planned_counts

    def _allocate_for_assignment(self, arrived, assignment, current_time):
        cpu_alloc_map = {}
        adaptive_vs = self.lyapunov.get_all_adaptive_v()

        for sid, server in enumerate(self.servers):
            assigned_tasks = [t for t in arrived if assignment.get(t.idx) == sid]
            alloc = self.resource_allocator.optimize(
                assigned_tasks,
                server.capacity,
                current_time=current_time,
                queue=self.lyapunov.get_queue(sid),
            )
            for tid, val in alloc.items():
                cpu_alloc_map[(sid, tid)] = val
        return cpu_alloc_map, adaptive_vs

    def _initial_assignment(self, arrived, current_time):
        assignment = {}
        cpu_alloc_map = {}
        adaptive_vs = self.lyapunov.get_all_adaptive_v()
        planned_time = self.server_available_time.copy()
        planned_counts = self.server_task_counts.copy()

        for task in sorted(arrived, key=lambda t: self._urgency_key(t, current_time)):
            best_server, best_cost, edge_completion = self.scheduler.best_response(
                task=task,
                servers=self.servers,
                cpu_alloc_map=cpu_alloc_map,
                virtual_queues=self.lyapunov.virtual_queues,
                adaptive_vs=adaptive_vs,
                current_time=current_time,
                server_available_times=planned_time,
                server_task_counts=planned_counts,
            )
            if self._should_cloud(task, best_server, best_cost, edge_completion):
                assignment[task.idx] = "cloud"
                self.decided_total += 1
            else:
                sid = int(best_server)
                assignment[task.idx] = sid
                start = max(planned_time[sid], max(float(task.timestamp), 0.0))
                planned_time[sid] = start + max(float(task.duration), 1.0)
                planned_counts[sid] += 1.0
                self.decided_total += 1
                self.decided_edge += 1
        # Keep final edge/cloud counters consistent after iterative assignment updates.
        self.decided_total -= len(arrived)
        self.decided_edge -= sum(1 for v in assignment.values() if v != "cloud")
        return assignment

    def _landing_edge(self, task, sid, task_arr, edge_output, current_time):
        sid = int(sid)
        server = self.servers[sid]
        if not server.can_allocate(task):
            return False

        server.allocate_task(task, current_time)
        row = list(task_arr[task.idx])
        row.append(sid)
        edge_output.append(row)

        start = max(self.server_available_time[sid], max(float(task.timestamp), 0.0))
        self.server_available_time[sid] = start + max(float(task.duration), 1.0)
        self.server_task_counts[sid] += 1.0
        self.lyapunov.update_with_assignment(sid, task.get_resource_vector())
        return True

    def schedule(self, task_list):
        task_arr = np.asarray(task_list, dtype=np.float64)
        if task_arr.ndim == 1:
            task_arr = task_arr.reshape(1, -1)

        tasks = [Task(i, task_arr[i]) for i in range(len(task_arr))]
        edge_output = []
        cloud_output = []

        time = 0
        waiting = tasks.copy()

        while time < self.max_time and (waiting or any(s.running_tasks for s in self.servers)):
            time = self._jump_time_if_idle(time, waiting)

            for server in self.servers:
                server.update_running_tasks()

            resource_usages = [server.get_utilization() for server in self.servers]
            self.lyapunov.update_all(resource_usages)

            arrived = [t for t in waiting if t.timestamp <= time]
            if not arrived:
                time += 1
                continue

            assignment = self._initial_assignment(arrived, current_time=time)

            changed = True
            iteration = 0
            max_iter = int(os.environ.get("DYNAMOSS_MAX_ITER", 12))

            while changed and iteration < max_iter:
                changed = False
                iteration += 1
                cpu_alloc_map, adaptive_vs = self._allocate_for_assignment(arrived, assignment, current_time=time)
                planned_time, planned_counts = self._planned_state(arrived, assignment)

                for task in sorted(arrived, key=lambda t: self._urgency_key(t, time)):
                    best_server, best_cost, edge_completion = self.scheduler.best_response(
                        task=task,
                        servers=self.servers,
                        cpu_alloc_map=cpu_alloc_map,
                        virtual_queues=self.lyapunov.virtual_queues,
                        adaptive_vs=adaptive_vs,
                        current_time=time,
                        server_available_times=planned_time,
                        server_task_counts=planned_counts,
                    )
                    if self._should_cloud(task, best_server, best_cost, edge_completion):
                        new_assign = "cloud"
                    else:
                        new_assign = int(best_server)

                    if assignment.get(task.idx) != new_assign:
                        assignment[task.idx] = new_assign
                        changed = True

            # Apply the final assignment and update edge/cloud counters.
            for task in sorted(arrived, key=lambda t: self._urgency_key(t, time)):
                final_assign = assignment.get(task.idx, "cloud")
                self.decided_total += 1

                if final_assign == "cloud" or final_assign is None:
                    cloud_output.append(task_arr[task.idx])
                else:
                    ok = self._landing_edge(task, final_assign, task_arr, edge_output, current_time=time)
                    if ok:
                        self.decided_edge += 1
                    else:
                        cloud_output.append(task_arr[task.idx])

                waiting.remove(task)

            time += 1

        for task in waiting:
            cloud_output.append(task_arr[task.idx])

        return edge_output, cloud_output
