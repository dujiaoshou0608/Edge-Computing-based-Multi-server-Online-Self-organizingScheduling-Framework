# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

CPU_IDX = 0
IO_IDX = 1
BANDWIDTH_IDX = 2
RAM_IDX = 3
TIMESTAMP_IDX = 4
DURATION_IDX = 5


def safe_2d(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


class PriorityEstimator:
    """Dynamic-priority module used by DPTORA-style baseline.

    It does not use labels. Priority is computed online from resource pressure,
    duration, estimated waiting risk, and cloud-edge delay relationship.
    """
    def __init__(self, delay=100.0):
        self.delay = float(delay)

    def priority_features(self, row, server_available_time, server_task_count, edge_count, cloud_count, max_ts, max_dur):
        cpu, io, bw, ram = [float(row[i]) if row.size > i else 0.0 for i in range(4)]
        arrival = float(row[TIMESTAMP_IDX]) if row.size > TIMESTAMP_IDX else 0.0
        duration = max(float(row[DURATION_IDX]) if row.size > DURATION_IDX else 1.0, 1.0)
        total = max(edge_count + cloud_count, 1)
        min_wait = max(float(np.min(server_available_time)) - arrival, 0.0) if len(server_available_time) else 0.0
        mean_wait = float(np.mean(np.maximum(server_available_time - arrival, 0.0))) if len(server_available_time) else 0.0
        resource_sum = float(np.clip(cpu,0,2)+np.clip(io,0,2)+np.clip(bw,0,2)+np.clip(ram,0,2))
        load_var = float(np.var(server_task_count)) / max(total + 1, 1)
        cloud_edge_gap = (duration + self.delay - (min_wait + duration)) / (max_dur + self.delay + 1.0)
        duration_norm = duration / (max_dur + 1.0)
        wait_risk = mean_wait / (max_dur + max_ts + 1.0)
        # Higher means urgent or important.
        priority = 0.38*duration_norm + 0.26*wait_risk + 0.18*min(resource_sum/4.0,1.0) + 0.12*load_var + 0.06*max(-cloud_edge_gap, 0.0)
        priority = float(np.clip(priority, 0.0, 1.0))
        return np.asarray([priority, duration_norm, wait_risk, min(resource_sum/4.0,1.0), load_var, cloud_edge_gap], dtype=np.float32)


class DPTORAEnv:
    """Two-stage dynamic-priority-aware task offloading and resource allocation environment.

    Stage 1: dynamic priority estimation for each arriving task.
    Stage 2: shared priority-aware policy chooses edge server or cloud, while reward
             jointly reflects completion, waiting, load balance, resource usage and
             priority-sensitive delay.
    """
    obs_dim = 24  # 18 candidate features + 6 priority features

    def __init__(self, task_list, server_m=5, delay=100.0, reward_weights=None):
        self.raw_tasks = safe_2d(task_list)
        self.server_m = int(server_m)
        self.delay = float(delay)
        self.priority = PriorityEstimator(delay)
        self.max_ts = max(float(np.max(self.raw_tasks[:, TIMESTAMP_IDX])) if len(self.raw_tasks) else 1.0, 1.0)
        self.max_dur = max(float(np.max(self.raw_tasks[:, DURATION_IDX])) if len(self.raw_tasks) else 1.0, 1.0)
        self.reward_weights = dict(completion=1.0, waiting=0.7, priority=1.25, load=0.08, cloud=0.10, util=0.10)
        if reward_weights: self.reward_weights.update(reward_weights)
        self.reset()

    @property
    def action_dim(self): return self.server_m + 1

    @property
    def global_dim(self): return 6 + self.server_m + self.server_m + 2 + 6

    def reset(self):
        self.t = 0
        self.server_available_time = np.zeros(self.server_m, dtype=np.float64)
        self.server_busy = np.zeros(self.server_m, dtype=np.float64)
        self.server_task_count = np.zeros(self.server_m, dtype=np.float64)
        self.edge_count = 0; self.cloud_count = 0
        self.total_completion = 0.0; self.total_waiting = 0.0; self.priority_completion = 0.0
        self.edge_rows = []; self.cloud_rows = []
        return self._get_obs()

    def done(self): return self.t >= len(self.raw_tasks)
    def current_task(self): return self.raw_tasks[self.t]

    def _task_basic(self, row):
        cpu, io, bw, ram = [float(row[i]) if row.size > i else 0.0 for i in range(4)]
        arrival = float(row[TIMESTAMP_IDX]) if row.size > TIMESTAMP_IDX else 0.0
        duration = float(row[DURATION_IDX]) if row.size > DURATION_IDX else 0.0
        return np.asarray([np.clip(cpu,0,2),np.clip(io,0,2),np.clip(bw,0,2),np.clip(ram,0,2), arrival/(self.max_ts+1.0), duration/(self.max_dur+1.0)], dtype=np.float32)

    def _candidate_base18(self, row, sid):
        resources = np.asarray([float(row[i]) if row.size > i else 0.0 for i in range(4)], dtype=np.float32)
        resources = np.clip(resources, 0.0, 2.0)
        arrival = float(row[TIMESTAMP_IDX]) if row.size > TIMESTAMP_IDX else 0.0
        duration = max(float(row[DURATION_IDX]) if row.size > DURATION_IDX else 1.0, 1.0)
        total = max(self.edge_count + self.cloud_count, 1)
        edge_ratio = self.edge_count / total; cloud_ratio = self.cloud_count / total
        if sid < self.server_m:
            wait_est = max(float(self.server_available_time[sid]) - arrival, 0.0)
            load_time = float(self.server_available_time[sid]) / (self.max_ts + self.max_dur + 1.0)
            count_norm = float(self.server_task_count[sid]) / max(total + 1, 1)
            avg_count = float(np.mean(self.server_task_count)) if self.server_m else 0.0
            imbalance = abs(float(self.server_task_count[sid]) - avg_count) / max(total + 1, 1)
            is_cloud = 0.0; sid_norm = sid / max(self.server_m - 1, 1); cloud_delay_norm = 0.0
            predicted_completion = wait_est + duration
        else:
            wait_est = 0.0; load_time = 0.0; count_norm = 0.0
            imbalance = abs(cloud_ratio - edge_ratio)
            is_cloud = 1.0; sid_norm = 1.0; cloud_delay_norm = self.delay / (self.max_dur + self.delay + 1.0)
            predicted_completion = duration + self.delay
        extra = np.asarray([is_cloud, sid_norm, wait_est/(self.max_dur+1.0), load_time, count_norm, imbalance, edge_ratio, cloud_ratio, cloud_delay_norm, predicted_completion/(self.max_dur+self.delay+self.max_ts+1.0), 1.0/(duration+1.0), np.sum(resources)], dtype=np.float32)
        return np.concatenate([self._task_basic(row), extra]).astype(np.float32)

    def _priority_feat(self, row):
        return self.priority.priority_features(row, self.server_available_time, self.server_task_count, self.edge_count, self.cloud_count, self.max_ts, self.max_dur)

    def _get_obs(self):
        if self.done():
            return np.zeros((self.action_dim, self.obs_dim), dtype=np.float32), np.zeros(self.global_dim, dtype=np.float32)
        row = self.current_task()
        pf = self._priority_feat(row)
        cand = np.stack([np.concatenate([self._candidate_base18(row, sid), pf]) for sid in range(self.action_dim)]).astype(np.float32)
        total = max(self.edge_count + self.cloud_count, 1)
        glob = np.concatenate([self._task_basic(row), (self.server_available_time/(self.max_ts+self.max_dur+1.0)).astype(np.float32), (self.server_task_count/max(total+1,1)).astype(np.float32), np.asarray([self.edge_count/total,self.cloud_count/total], dtype=np.float32), pf]).astype(np.float32)
        return cand, glob

    def step(self, action):
        row = self.current_task(); action = int(action)
        arrival = float(row[TIMESTAMP_IDX]); duration = max(float(row[DURATION_IDX]), 1.0)
        pf = self._priority_feat(row); prio = float(pf[0])
        if action >= self.server_m:
            completion = duration + self.delay; waiting = 0.0
            self.cloud_count += 1; self.cloud_rows.append(row.copy()); is_cloud = True
        else:
            sid = max(0, min(action, self.server_m-1))
            start = max(float(self.server_available_time[sid]), arrival)
            finish = start + duration
            completion = finish - arrival; waiting = start - arrival
            self.server_available_time[sid] = finish; self.server_busy[sid] += duration; self.server_task_count[sid] += 1
            self.edge_count += 1; self.edge_rows.append(np.concatenate([row.copy(), np.asarray([sid], dtype=np.float32)])); is_cloud = False
        self.total_completion += completion; self.total_waiting += waiting; self.priority_completion += (1.0 + prio) * completion
        load_var = float(np.var(self.server_task_count))
        total = max(self.edge_count+self.cloud_count, 1); cloud_ratio = self.cloud_count/total
        running_edge = float(np.max(self.server_available_time)) if self.edge_count else 0.0
        util = float(np.mean(np.clip(self.server_busy / max(running_edge, 1.0), 0, 1))) if self.edge_count else 0.0
        w = self.reward_weights
        completion_norm = completion/(self.max_dur+self.delay+self.max_ts+1.0)
        waiting_norm = waiting/(self.max_dur+self.max_ts+1.0)
        reward = -(w['completion']*completion_norm + w['waiting']*waiting_norm + w['priority']*prio*completion_norm + w['load']*load_var/max(self.t+2,1) + w['cloud']*max(cloud_ratio-0.70,0.0) + w['util']*abs(util-0.75))
        self.t += 1
        return self._get_obs(), float(reward), self.done(), {'completion':completion,'waiting':waiting,'priority':prio,'is_cloud':is_cloud}

    def metrics(self):
        total = self.edge_count + self.cloud_count
        running_edge = float(np.max(self.server_available_time)) if self.edge_count else 0.0
        if self.cloud_count:
            arr = np.asarray(self.cloud_rows, dtype=np.float32)
            running_cloud = float(np.max(arr[:, TIMESTAMP_IDX] + arr[:, DURATION_IDX] + self.delay))
        else: running_cloud = 0.0
        makespan = max(running_edge, running_cloud)
        util = float(np.mean(np.clip(self.server_busy / max(running_edge, 1.0), 0.0, 1.0))) if self.edge_count else 0.0
        return dict(makespan=makespan, avg_completion=self.total_completion/max(total,1), avg_waiting=self.total_waiting/max(total,1), priority_completion=self.priority_completion/max(total,1), load_variance=float(np.var(self.server_task_count)), resource_utilization=util, edge_ratio=self.edge_count/max(total,1), cloud_ratio=self.cloud_count/max(total,1))


class GATMAEnv:
    """Cooperative GAT-MADRL environment.

    Nodes: [task node] + edge-server nodes + [cloud node].
    Actor uses graph attention to generate message-aware solution actions.
    """
    node_dim = 16

    def __init__(self, task_list, server_m=5, delay=100.0, reward_weights=None):
        self.raw_tasks = safe_2d(task_list)
        self.server_m = int(server_m)
        self.delay = float(delay)
        self.max_ts = max(float(np.max(self.raw_tasks[:, TIMESTAMP_IDX])) if len(self.raw_tasks) else 1.0, 1.0)
        self.max_dur = max(float(np.max(self.raw_tasks[:, DURATION_IDX])) if len(self.raw_tasks) else 1.0, 1.0)
        self.reward_weights = dict(completion=1.0, waiting=0.7, load=0.12, cloud=0.10, util=0.10, msg=0.02)
        if reward_weights: self.reward_weights.update(reward_weights)
        self.reset()

    @property
    def action_dim(self): return self.server_m + 1
    @property
    def global_dim(self): return self.node_dim * (self.server_m + 2) + 2

    def reset(self):
        self.t=0
        self.server_available_time=np.zeros(self.server_m,dtype=np.float64)
        self.server_busy=np.zeros(self.server_m,dtype=np.float64)
        self.server_task_count=np.zeros(self.server_m,dtype=np.float64)
        self.edge_count=0; self.cloud_count=0; self.total_completion=0.0; self.total_waiting=0.0
        self.edge_rows=[]; self.cloud_rows=[]; self.last_message_norm=0.0
        return self._get_obs()
    def done(self): return self.t >= len(self.raw_tasks)
    def current_task(self): return self.raw_tasks[self.t]

    def _node_features(self):
        if self.done(): return np.zeros((self.server_m+2,self.node_dim), dtype=np.float32)
        row=self.current_task(); total=max(self.edge_count+self.cloud_count,1)
        arrival=float(row[TIMESTAMP_IDX]); duration=max(float(row[DURATION_IDX]),1.0)
        edge_ratio=self.edge_count/total; cloud_ratio=self.cloud_count/total
        res=np.asarray([float(row[i]) if row.size>i else 0.0 for i in range(4)], dtype=np.float32); res=np.clip(res,0,2)
        nodes=[]
        # task node
        nodes.append(np.asarray([1,0,0, res[0],res[1],res[2],res[3], arrival/(self.max_ts+1), duration/(self.max_dur+1), edge_ratio,cloud_ratio,0,0,0,0,0], dtype=np.float32))
        for sid in range(self.server_m):
            wait=max(float(self.server_available_time[sid])-arrival,0.0)
            finish=max(float(self.server_available_time[sid]), arrival)+duration
            count_norm=float(self.server_task_count[sid])/max(total+1,1)
            avg_count=float(np.mean(self.server_task_count)) if self.server_m else 0.0
            imbalance=abs(float(self.server_task_count[sid])-avg_count)/max(total+1,1)
            load_time=float(self.server_available_time[sid])/(self.max_ts+self.max_dur+1)
            nodes.append(np.asarray([0,1,0, res[0],res[1],res[2],res[3], sid/max(self.server_m-1,1), wait/(self.max_dur+1), finish/(self.max_ts+self.max_dur+self.delay+1), count_norm, imbalance, load_time, edge_ratio, cloud_ratio, np.sum(res)], dtype=np.float32))
        nodes.append(np.asarray([0,0,1, res[0],res[1],res[2],res[3],1.0,0.0,(duration+self.delay)/(self.max_ts+self.max_dur+self.delay+1),0,abs(cloud_ratio-edge_ratio),self.delay/(self.max_dur+self.delay+1),edge_ratio,cloud_ratio,np.sum(res)], dtype=np.float32))
        return np.stack(nodes).astype(np.float32)

    def _get_obs(self):
        nodes=self._node_features()
        glob=np.concatenate([nodes.reshape(-1), np.asarray([self.edge_count/max(self.edge_count+self.cloud_count,1), self.cloud_count/max(self.edge_count+self.cloud_count,1)], dtype=np.float32)]).astype(np.float32)
        return nodes, glob

    def step(self, action):
        row=self.current_task(); action=int(action)
        arrival=float(row[TIMESTAMP_IDX]); duration=max(float(row[DURATION_IDX]),1.0)
        if action>=self.server_m:
            completion=duration+self.delay; waiting=0.0; self.cloud_count+=1; self.cloud_rows.append(row.copy()); is_cloud=True
        else:
            sid=max(0,min(action,self.server_m-1))
            start=max(float(self.server_available_time[sid]), arrival); finish=start+duration
            completion=finish-arrival; waiting=start-arrival
            self.server_available_time[sid]=finish; self.server_busy[sid]+=duration; self.server_task_count[sid]+=1; self.edge_count+=1
            self.edge_rows.append(np.concatenate([row.copy(), np.asarray([sid], dtype=np.float32)])); is_cloud=False
        self.total_completion+=completion; self.total_waiting+=waiting
        load_var=float(np.var(self.server_task_count)); total=max(self.edge_count+self.cloud_count,1); cloud_ratio=self.cloud_count/total
        running_edge=float(np.max(self.server_available_time)) if self.edge_count else 0.0
        util=float(np.mean(np.clip(self.server_busy/max(running_edge,1.0),0,1))) if self.edge_count else 0.0
        w=self.reward_weights
        reward=-(w['completion']*completion/(self.max_dur+self.delay+self.max_ts+1) + w['waiting']*waiting/(self.max_dur+self.max_ts+1) + w['load']*load_var/max(self.t+2,1) + w['cloud']*max(cloud_ratio-0.70,0) + w['util']*abs(util-0.75))
        self.t+=1
        return self._get_obs(), float(reward), self.done(), {'completion':completion,'waiting':waiting,'is_cloud':is_cloud}

    def metrics(self):
        total=self.edge_count+self.cloud_count
        running_edge=float(np.max(self.server_available_time)) if self.edge_count else 0.0
        if self.cloud_count:
            arr=np.asarray(self.cloud_rows,dtype=np.float32); running_cloud=float(np.max(arr[:,TIMESTAMP_IDX]+arr[:,DURATION_IDX]+self.delay))
        else: running_cloud=0.0
        util=float(np.mean(np.clip(self.server_busy/max(running_edge,1.0),0,1))) if self.edge_count else 0.0
        return dict(makespan=max(running_edge,running_cloud), avg_completion=self.total_completion/max(total,1), avg_waiting=self.total_waiting/max(total,1), load_variance=float(np.var(self.server_task_count)), resource_utilization=util, edge_ratio=self.edge_count/max(total,1), cloud_ratio=self.cloud_count/max(total,1))
