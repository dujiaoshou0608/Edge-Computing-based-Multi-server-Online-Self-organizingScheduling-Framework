import random

import numpy as np
import pymysql
import torch
import yaml
from torch.utils.data.dataset import Dataset
from tqdm import tqdm


class DataGenerator(Dataset):
    def __init__(self, cfg):
        """Load PSNet training samples from the configured MySQL dataset."""
        self.db = DataGenerator.connect()
        self.cursor = self.db.cursor()
        self.dataset = cfg.dataset
        self.data = torch.empty((0, cfg.task_n, 6))

        print("generating data...")
        for _ in tqdm(range(cfg.samples)):
            instance = self.get_data_instance(cfg)
            self.data = torch.cat((self.data, instance), dim=0)
        print("generate data done")

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)

    @staticmethod
    def connect():
        """Create a MySQL connection using database.yaml."""
        with open('database.yaml', 'r') as file:
            database_info = yaml.safe_load(file)

        mysql_info = database_info['mysql']
        host = mysql_info['host']
        user = mysql_info['user']
        passwd = mysql_info['passwd']

        return pymysql.connect(host=host, user=user, passwd=passwd, db='edge_task_scheduling', charset='utf8')

    def get_data_instance(self, cfg):
        query = 'SELECT MAX(id) FROM {}'.format(self.dataset)
        self.cursor.execute(query)
        max_id = self.cursor.fetchone()[0] - cfg.task_n
        start_id = random.randint(0, max_id)

        query = 'SELECT * FROM {} WHERE id > {} LIMIT {}'.format(self.dataset, start_id, cfg.task_n)
        self.cursor.execute(query)
        task_list = self.cursor.fetchall()
        task_list = np.array(task_list)[:, 1:-2]
        task_list[:, 4] = abs(task_list[:, 4] - task_list[-1][4])

        return torch.tensor(task_list, dtype=torch.float32).unsqueeze(0)
