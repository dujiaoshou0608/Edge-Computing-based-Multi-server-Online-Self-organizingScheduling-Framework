# -*- coding: utf-8 -*-
from dataclasses import dataclass, asdict
import os
import pickle


@dataclass
class TrainConfig:
    # Dataset settings.
    dataset: str = "all"
    datasets: tuple = ("eua_dataset", "google_cluster_trace", "alibaba_cluster_trace")
    database_yaml: str = "database.yaml"
    database_backend: str = "mysql"  # mysql/sqlite/auto
    use_mock: bool = False

    # Edge-cloud environment settings.
    samples: int = 50
    task_n: int = 128
    server_m: int = 5
    n_servers: int = 5
    delay: float = 100.0
    cloud_delay: float = 100.0
    max_time: int = 10000

    # Training hyperparameters.
    episodes: int = 800
    total_episodes: int = 800
    hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    batch_size: int = 256
    buffer_size: int = 100000
    tau: float = 0.01
    temperature: float = 0.8
    epsilon_start: float = 0.35
    epsilon_end: float = 0.03
    epsilon_decay: int = 600
    exploration_noise: float = 0.15
    policy_delay: int = 2
    policy_noise: float = 0.08
    noise_clip: float = 0.15
    seed: int = 42
    cuda_dv: int = 0
    device_type: str = "auto"  # auto/cpu/gpu
    device: str = "auto"
    log_interval: int = 50
    resume: bool = True

    # Algorithm-specific parameters used by the GAT-MADRL training pipeline.
    lr: float = 3e-4
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    gat_hidden_dim: int = 96
    gat_heads: int = 4
    target_edge_ratio: float = 0.50
    cloud_overuse_threshold: float = 0.70
    priority_weight: float = 1.0
    resource_weight: float = 0.35
    load_weight: float = 0.08
    cloud_penalty_weight: float = 0.10
    algo: str = "auto"

    # Output paths.
    config_root: str = "config"
    log_root: str = "log"
    model_root: str = "model"
    out_dir: str = "model"
    save_legacy_marl_path: bool = True
    legacy_model_root: str = "../marl_edgecloud/model"

    def __post_init__(self):
        """Keep equivalent configuration fields synchronized."""
        if self.n_servers != self.server_m:
            self.n_servers = self.server_m
        if self.cloud_delay != self.delay:
            self.cloud_delay = self.delay
        if self.total_episodes != self.episodes:
            self.total_episodes = self.episodes
        self.device = self.device_type if self.device_type in ("auto", "cpu", "gpu") else self.device
        self.out_dir = self.model_root
        self.lr = float(self.actor_lr)

    def to_dict(self):
        d = asdict(self)
        d["server_m"] = int(d.get("server_m", d.get("n_servers", 5)))
        d["n_servers"] = int(d.get("n_servers", d.get("server_m", 5)))
        d["delay"] = float(d.get("delay", d.get("cloud_delay", 100.0)))
        d["cloud_delay"] = float(d.get("cloud_delay", d.get("delay", 100.0)))
        d["episodes"] = int(d.get("episodes", d.get("total_episodes", 800)))
        d["total_episodes"] = int(d.get("total_episodes", d.get("episodes", 800)))
        d["device"] = d.get("device_type", d.get("device", "auto"))
        d["out_dir"] = d.get("model_root", "model")
        d["lr"] = float(d.get("actor_lr", d.get("lr", 3e-4)))
        return d

    def save(self, path="config/config.pkl"):
        self.__post_init__()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path="config/config.pkl"):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, TrainConfig):
            obj.__post_init__()
            return obj
        if isinstance(obj, dict):
            valid = {k for k in TrainConfig.__dataclass_fields__.keys()}
            cfg = TrainConfig(**{k: v for k, v in obj.items() if k in valid})
            cfg.__post_init__()
            return cfg
        if hasattr(obj, "__dict__"):
            valid = {k for k in TrainConfig.__dataclass_fields__.keys()}
            cfg = TrainConfig(**{k: v for k, v in vars(obj).items() if k in valid})
            cfg.__post_init__()
            return cfg
        raise TypeError(f"Unsupported config object: {type(obj)}")
