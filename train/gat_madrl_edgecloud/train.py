# -*- coding: utf-8 -*-
import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from config import TrainConfig
from data import DataGenerator, VALID_DATASETS
from common.trainers import train_dptora, train_gat_madrl

ALGO = "gat_madrl"
ALGO_PRINT = "Cooperative GAT-MADRL"


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def choose_device(cfg):
    if cfg.device_type == "cpu": return torch.device("cpu")
    if cfg.device_type == "gpu" and torch.cuda.is_available(): return torch.device(f"cuda:{cfg.cuda_dv}")
    return torch.device(f"cuda:{cfg.cuda_dv}" if torch.cuda.is_available() else "cpu")


def _as_raw(data):
    """
    Convert DataGenerator output to a NumPy array while preserving the
    [samples, task_n, feature_dim] episode structure.
    """
    arr = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    return np.asarray(arr, dtype=np.float32)


def load_raw_for_dataset(cfg, dataset):
    old = cfg.dataset
    cfg.dataset = dataset
    dg = DataGenerator(cfg)
    raw = _as_raw(dg.data)
    cfg.dataset = old
    return raw


def train_one_dataset(dataset_name, raw_tasks_data, cfg):
    set_seed(int(cfg.seed))
    device = choose_device(cfg)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    raw = np.asarray(raw_tasks_data, dtype=np.float32)
    print(f"========== Train {ALGO_PRINT} on {dataset_name} ==========")
    print(f"device={device}, raw={raw.shape}, task_n={cfg.task_n}, server_m={cfg.server_m}, delay={cfg.delay}, episodes={cfg.episodes}")
    if ALGO == "dptora":
        ckpt = train_dptora(raw, cfg, device)
    elif ALGO == "gat_madrl":
        ckpt = train_gat_madrl(raw, cfg, device)
    else:
        raise ValueError(ALGO)
    model_dir = Path(cfg.model_root) / dataset_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{ALGO}.ckpt"
    ckpt.update({'algorithm': ALGO_PRINT, 'algo': ALGO, 'dataset': dataset_name})
    torch.save(ckpt, model_path)
    meta = {k:v for k,v in ckpt.items() if not k.endswith('state_dict')}
    with open(model_dir / f"{ALGO}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Also copy the checkpoint to the shared benchmark loading path.
    legacy_dir = Path(cfg.legacy_model_root) / dataset_name
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_path = legacy_dir / f"{ALGO}.ckpt"
    shutil.copy2(model_path, legacy_path)
    print(f"[{ALGO_PRINT}] saved: {model_path}")
    print(f"[{ALGO_PRINT}] copied: {legacy_path}")
    return {"model_path": str(model_path), "legacy_path": str(legacy_path), "meta": meta}


def train_from_config(cfg):
    if isinstance(cfg, (str, os.PathLike)):
        cfg = TrainConfig.load(str(cfg))
    cfg.algo = ALGO
    datasets = list(cfg.datasets) if cfg.dataset == "all" else [cfg.dataset]
    results = {}
    Path(cfg.log_root).mkdir(exist_ok=True, parents=True)
    for ds in datasets:
        if ds not in VALID_DATASETS:
            raise ValueError(f"非法数据集: {ds}")
        raw = load_raw_for_dataset(cfg, ds)
        results[ds] = train_one_dataset(ds, raw, cfg)
    print("Saved checkpoints:")
    for ds, info in results.items():
        print(ds, "->", info["model_path"])
    return results


def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--task_n", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--server_m", type=int, default=None)
    p.add_argument("--delay", type=float, default=None)
    p.add_argument("--device_type", type=str, default=None)
    return p


def cfg_from_args(args):
    cfg = TrainConfig.load(args.config) if args.config else TrainConfig()
    for k in ["dataset", "episodes", "task_n", "samples", "server_m", "delay", "device_type"]:
        v = getattr(args, k, None)
        if v is not None: setattr(cfg, k, v)
    return cfg


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    cfg = cfg_from_args(args)
    Path(cfg.config_root).mkdir(exist_ok=True, parents=True)
    cfg.save(os.path.join(cfg.config_root, "config.pkl"))
    train_from_config(cfg)
