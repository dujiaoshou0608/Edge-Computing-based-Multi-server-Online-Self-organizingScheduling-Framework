# -*- coding: utf-8 -*-
import random
import sqlite3
import yaml
import numpy as np
import os
import pymysql

from algorithms.objective import timestamp_idx


class DataGenerator:
    def __init__(self, dataset):
        self.dataset = dataset
        self.db = DataGenerator.connect(dataset)
        self.cursor = self.db.cursor()

    @staticmethod
    def connect(dataset):
        with open('database.yaml', 'r') as file:
            db_cfg = yaml.safe_load(file)

        # Use MySQL for the supported trace datasets when available.
        if dataset in ["alibaba_cluster_trace", "google_cluster_trace", "eua_dataset"]:
            mysql_cfg = db_cfg["mysql"]
            try:
                conn = pymysql.connect(
                    host=mysql_cfg["host"],
                    port=mysql_cfg["port"],
                    user=mysql_cfg["user"],
                    password=mysql_cfg["password"],
                    database=mysql_cfg["database"],
                    cursorclass=pymysql.cursors.Cursor
                )
                print(f"[DataGenerator] Connected to MySQL for dataset '{dataset}'")
                return conn
            except Exception as e:
                print(f"[DataGenerator] MySQL connection failed for {dataset}: {e}")
                print("[DataGenerator] Falling back to SQLite...")
                pass

        # Use SQLite as the default local data source.
        sqlite_file = db_cfg["sqlite"]["database_file"]
        if not os.path.exists(sqlite_file):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(current_dir, '../..'))
            sqlite_file = os.path.join(project_root, 'edge_task_scheduling.db')
            print(f"[DataGenerator] Using SQLite database at {sqlite_file}")

        return sqlite3.connect(sqlite_file)

    def _generate_synthetic(self, task_n):
        """Generate a synthetic non-stationary edge-cloud workload."""
        print("[DataGenerator] Using dynamic synthetic edge-cloud workload.")

        task_list = np.zeros((task_n, 6))

        timestamps = []
        current_time = 0

        for i in range(task_n):
            if i < task_n * 0.3:
                gap = np.random.exponential(5)
            elif i < task_n * 0.6:
                gap = np.random.exponential(0.5)
            else:
                gap = np.random.exponential(2)

            current_time += gap
            timestamps.append(current_time)

        task_list[:, 0] = np.random.uniform(0.2, 1.5, task_n)
        task_list[:, 1] = np.random.uniform(0.1, 1.0, task_n)
        task_list[:, 2] = np.random.uniform(0.1, 1.0, task_n)
        task_list[:, 3] = np.random.uniform(0.1, 1.0, task_n)

        task_list[:, 4] = timestamps
        task_list[:, 5] = np.random.uniform(5, 20, task_n)

        return task_list

    def get_instance(self, task_n=500, server_m=5):
        """Load a task instance from the selected dataset or generate a synthetic fallback."""
        if self.dataset == "synthetic":
            return self._generate_synthetic(task_n)

        task_n_per_server = max(task_n // server_m, 1)

        try:
            query = f"SELECT MAX(id) FROM {self.dataset}"
            self.cursor.execute(query)
            row = self.cursor.fetchone()
        except Exception as e:
            print(f"[DataGenerator Warning] Query failed: {e}")
            return self._generate_synthetic(task_n)

        if row is None or row[0] is None:
            print("[DataGenerator Warning] Dataset empty, fallback to synthetic.")
            return self._generate_synthetic(task_n)

        max_id = row[0] - task_n_per_server
        if max_id <= 0:
            print("[DataGenerator Warning] Dataset too small, fallback to synthetic.")
            return self._generate_synthetic(task_n)

        start_id = random.randint(0, max_id)

        try:
            query = (
                f"SELECT * FROM {self.dataset} "
                f"WHERE id > {start_id} LIMIT {task_n_per_server}"
            )
            self.cursor.execute(query)
            task_list = self.cursor.fetchall()
        except Exception as e:
            print(f"[DataGenerator Warning] Fetch failed: {e}")
            return self._generate_synthetic(task_n)

        if task_list is None or len(task_list) == 0:
            print("[DataGenerator Warning] No rows fetched, fallback to synthetic.")
            return self._generate_synthetic(task_n)

        task_list = np.array(task_list)[:, 1:7]
        task_list[:, timestamp_idx] = abs(
            task_list[:, timestamp_idx] - task_list[-1][timestamp_idx]
        )

        return task_list
