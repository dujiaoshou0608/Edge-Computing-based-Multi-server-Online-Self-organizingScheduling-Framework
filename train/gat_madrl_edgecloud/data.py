# -*- coding: utf-8 -*-
import os
import random
import sqlite3
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from tqdm import tqdm

VALID_DATASETS = {"eua_dataset", "google_cluster_trace", "alibaba_cluster_trace"}


def make_mock_tasks(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    cpu = rng.beta(2, 5, size=n)
    io = rng.beta(2, 6, size=n)
    bw = rng.beta(2, 6, size=n)
    ram = rng.beta(2, 5, size=n)
    ts = np.sort(rng.randint(0, max(50, n // 4), size=n))
    duration = rng.randint(1, 80, size=n)
    lat = rng.uniform(0, 1, size=n)
    lon = rng.uniform(0, 1, size=n)
    return np.stack([cpu, io, bw, ram, ts, duration, lat, lon], axis=1).astype(np.float32)


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _normalize_task_array(rows):
    """Normalize sampled database rows to [cpu, io, bandwidth, ram, timestamp, duration, latitude, longitude]."""
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty((0, 8), dtype=np.float32)
    if arr.shape[1] >= 9:
        arr = arr[:, 1:9]
    elif arr.shape[1] > 8:
        arr = arr[:, :8]
    if arr.shape[1] < 8:
        pad = np.zeros((arr.shape[0], 8 - arr.shape[1]), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    if len(arr):
        base_ts = float(arr[0, 4])
        arr[:, 4] = np.maximum(arr[:, 4] - base_ts, 0.0)
    arr[:, 5] = np.maximum(np.round(arr[:, 5]), 1.0)

    # Normalize resource columns when the sampled values are not already ratios.
    res = arr[:, :4]
    col_max = np.maximum(np.nanmax(res, axis=0), 1e-6)
    if np.any(col_max > 1.0):
        arr[:, :4] = np.clip(res / col_max, 0.0, 1.0)
    else:
        arr[:, :4] = np.clip(res, 0.0, 1.0)
    return arr[:, :8].astype(np.float32)


class DataGenerator(Dataset):
    """
    Dataset loader for edge-cloud training.

    It reads the same three SQL tables used by the benchmark module and returns
    tensors with shape [samples, task_n, 8].
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.dataset = str(cfg.dataset)
        if self.dataset not in VALID_DATASETS:
            raise ValueError(f"dataset 必须是 {sorted(VALID_DATASETS)} 之一，当前为 {self.dataset}")
        self.samples = int(cfg.samples)
        self.task_n = int(cfg.task_n)
        self.backend = str(getattr(cfg, "database_backend", "mysql")).lower()
        self.yaml_path = getattr(cfg, "database_yaml", "database.yaml")
        if not os.path.exists(self.yaml_path) and os.path.exists("dataset.yaml"):
            self.yaml_path = "dataset.yaml"
        self.info = _load_yaml(self.yaml_path)
        data_list = []
        for i in tqdm(range(self.samples), desc=f"loading {self.dataset}"):
            data_list.append(torch.tensor(self.get_data_instance(i), dtype=torch.float32).unsqueeze(0))
        self.data = torch.cat(data_list, dim=0)
        print(f"[DataGenerator] backend={self.actual_backend}, dataset={self.dataset}, data shape={tuple(self.data.shape)}")

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)

    def _connect_mysql(self):
        import pymysql
        mysql = self.info.get("mysql", {}) or {}
        return pymysql.connect(
            host=mysql.get("host", "localhost"),
            port=int(mysql.get("port", 3306)),
            user=mysql.get("user", "root"),
            password=mysql.get("password", ""),
            database=mysql.get("database", "edge_task_scheduling"),
            charset=mysql.get("charset", "utf8mb4"),
        )

    def _sqlite_path(self):
        sql = self.info.get("sqlite", {}) or {}
        p = Path(sql.get("database_file", "edge_task_scheduling.db"))
        if not p.is_absolute():
            cwd = Path.cwd() / p
            if cwd.exists():
                return cwd
            return (Path.cwd().parents[1] / p).resolve() if len(Path.cwd().parents) > 1 else cwd
        return p

    def _query_mysql(self):
        db = self._connect_mysql()
        cur = db.cursor()
        try:
            cur.execute(f"SELECT MAX(id) FROM {self.dataset}")
            max_id = int(cur.fetchone()[0] or 0)
            start_id = random.randint(0, max(1, max_id - self.task_n - 1))
            cur.execute(
                f"SELECT * FROM {self.dataset} WHERE id > %s ORDER BY timestamp ASC, id ASC LIMIT %s",
                (start_id, self.task_n),
            )
            rows = cur.fetchall()
            self.actual_backend = "mysql"
            return _normalize_task_array(rows)
        finally:
            try: cur.close(); db.close()
            except Exception: pass

    def _query_sqlite(self):
        db_path = self._sqlite_path()
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        try:
            cur.execute(f"SELECT MAX(id) FROM {self.dataset}")
            val = cur.fetchone()[0]
            if val is None:
                raise RuntimeError(f"SQLite table {self.dataset} is empty")
            max_id = int(val)
            start_id = random.randint(0, max(1, max_id - self.task_n - 1))
            cur.execute(
                f"SELECT * FROM {self.dataset} WHERE id > ? ORDER BY timestamp ASC, id ASC LIMIT ?",
                (start_id, self.task_n),
            )
            rows = cur.fetchall()
            self.actual_backend = "sqlite"
            return _normalize_task_array(rows)
        finally:
            try: cur.close(); conn.close()
            except Exception: pass

    def get_data_instance(self, seed_offset=0):
        if self.backend == "mysql":
            arr = self._query_mysql()
        elif self.backend == "sqlite":
            arr = self._query_sqlite()
        else:
            try:
                arr = self._query_sqlite()
                if arr.shape[0] == 0:
                    arr = self._query_mysql()
            except Exception as e:
                print(f"[DataGenerator] sqlite unavailable/empty, fallback to mysql: {e}")
                arr = self._query_mysql()
        if arr.shape[0] == 0:
            raise RuntimeError(f"No rows sampled from {self.dataset}; please check database content.")
        if arr.shape[0] < self.task_n:
            # Repeat sampled rows when the selected table window is smaller than task_n.
            reps = int(np.ceil(self.task_n / arr.shape[0]))
            arr = np.tile(arr, (reps, 1))[:self.task_n]
        return arr[:self.task_n]
