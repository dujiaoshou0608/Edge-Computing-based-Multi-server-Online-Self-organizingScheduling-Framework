# -*- coding: utf-8 -*-
"""
Edge-cloud benchmark runner.

Backward compatible usage:
    python main.py 500 5 100 google_cluster_trace

Scalability usage:
    python main.py --scale --datasets all --task-ns 500 1000 2000 5000 10000 --server-ms 5 --delay 100 --num-runs 10
    python main.py --scale --datasets google_cluster_trace --task-ns 5000 50000 --server-ms 5 --num-runs 5 --algs-file ./algs_scale
"""
import argparse
import csv
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from algorithms.objective import get_objective
from data import DataGenerator

try:
    import torch
except Exception:
    torch = None

VALID_DATASETS = ("eua_dataset", "google_cluster_trace", "alibaba_cluster_trace")
METRIC_KEYS = [
    "running_time", "avg_completion_time", "avg_waiting_time", "load_variance",
    "resource_utilization", "edge_ratio", "cloud_ratio", "efficiency"
]


def check_modules_in_file(file_path):
    algs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name or name.startswith("#"):
                continue
            algs.append(importlib.import_module("." + name + ".main", package="algorithms"))
    return algs


def ensure_2d_array(x):
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _cuda_sync():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _call_algorithm(algorithm, task_list, dataset, delay, server_m):
    fn = algorithm.get_idx_list
    try:
        sig = inspect.signature(fn)
        if len(sig.parameters) >= 4:
            return fn(task_list, dataset, delay, server_m)
    except Exception:
        pass
    return fn(task_list, dataset, delay)


def start_exp(task_list, algorithm, dataset, delay, server_m):
    task_list_safe = ensure_2d_array(task_list.copy())
    os.environ["EDGE_SERVER_M"] = str(int(server_m))

    _cuda_sync()
    start = time.perf_counter()
    result = _call_algorithm(algorithm, task_list_safe, dataset, delay, server_m)
    _cuda_sync()
    end = time.perf_counter()

    if isinstance(result, tuple) and len(result) == 3:
        edge_task_list, cloud_task_list, icm_metrics = result
    elif isinstance(result, tuple) and len(result) == 2:
        edge_task_list, cloud_task_list = result
        icm_metrics = None
    else:
        raise ValueError(f"{algorithm.__name__} 应返回 (edge_task_list, cloud_task_list) 或三元组")

    objective = get_objective(
        edge_task_list,
        cloud_task_list,
        delay,
        icm_metrics=icm_metrics,
        server_m=server_m,
        task_feature_cols=task_list_safe.shape[1],
    )
    objective.set_efficiency((end - start) * 1000.0)
    return objective


def _algo_name(module):
    parts = module.__name__.split(".")
    return parts[-2] if len(parts) >= 3 else module.__name__


def _empty_metrics():
    return {k: [] for k in METRIC_KEYS}


def _empty_extremes():
    return {
        "makespan": {"min": float("inf"), "max": float("-inf")},
        "completion_time": {"min": float("inf"), "max": float("-inf")},
        "resource_utilization": {"min": float("inf"), "max": float("-inf")},
    }


def _update_extremes(ext, obj):
    ext["makespan"]["min"] = min(ext["makespan"]["min"], float(obj.running_time))
    ext["makespan"]["max"] = max(ext["makespan"]["max"], float(obj.running_time))
    ext["completion_time"]["min"] = min(ext["completion_time"]["min"], float(obj.avg_completion_time))
    ext["completion_time"]["max"] = max(ext["completion_time"]["max"], float(obj.avg_completion_time))
    ext["resource_utilization"]["min"] = min(ext["resource_utilization"]["min"], float(obj.resource_utilization))
    ext["resource_utilization"]["max"] = max(ext["resource_utilization"]["max"], float(obj.resource_utilization))


def _append_metrics(metrics, obj):
    metrics["running_time"].append(float(obj.running_time))
    metrics["avg_completion_time"].append(float(obj.avg_completion_time))
    metrics["avg_waiting_time"].append(float(obj.avg_waiting_time))
    metrics["load_variance"].append(float(obj.load_variance))
    metrics["resource_utilization"].append(float(obj.resource_utilization))
    metrics["edge_ratio"].append(float(obj.edge_ratio))
    metrics["cloud_ratio"].append(float(obj.cloud_ratio))
    metrics["efficiency"].append(float(obj.efficiency))


def summarize_metrics(metrics):
    n = len(metrics.get("running_time", []))
    out = {"successful_runs": int(n)}
    for key in METRIC_KEYS:
        vals = np.asarray(metrics.get(key, []), dtype=np.float64)
        if vals.size == 0:
            out[f"{key}_mean"] = None
            out[f"{key}_std"] = None
            out[f"{key}_ci95"] = None
            continue
        std = float(vals.std(ddof=0))
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = std
        out[f"{key}_ci95"] = float(1.96 * std / np.sqrt(max(vals.size, 1)))
    return out


def run_benchmark(task_n, server_m, delay, dataset, num_runs=50, algs_file="./algs", out_dir="results",
                  save_raw=True, continue_on_error=True, pre_generate=True):
    algorithm_list = check_modules_in_file(algs_file)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n========== Running {num_runs} experiments on {dataset.upper()} dataset ==========")
    print(f"task_n={task_n}, server_m={server_m}, delay={delay}, algs_file={algs_file}\n")

    data_generator = DataGenerator(dataset)
    if pre_generate:
        all_task_lists = [ensure_2d_array(data_generator.get_instance(task_n, server_m)) for _ in range(num_runs)]
    else:
        all_task_lists = None

    print("\n========== Edge-Cloud Scheduling Results ==========")
    results_summary = {}
    algorithm_extremes = {}
    summary_rows = []

    for algorithm in algorithm_list:
        name = _algo_name(algorithm)
        metrics = _empty_metrics()
        extremes = _empty_extremes()
        print(f"\nRunning {num_runs} experiments for algorithm: {name}")

        for i in range(num_runs):
            task_list = all_task_lists[i] if all_task_lists is not None else ensure_2d_array(data_generator.get_instance(task_n, server_m))
            try:
                obj = start_exp(task_list, algorithm, dataset, delay, server_m)
                _append_metrics(metrics, obj)
                _update_extremes(extremes, obj)
                if (i + 1) % 10 == 0 or (i + 1) == num_runs:
                    print(f"  Completed {i + 1}/{num_runs} runs...")
            except Exception as e:
                print(f"  ❌ Error in run {i + 1}: {repr(e)}")
                if not continue_on_error:
                    raise

        results_summary[name] = metrics
        algorithm_extremes[name] = extremes
        stat = summarize_metrics(metrics)
        stat.update({
            "dataset": dataset,
            "task_n": int(task_n),
            "server_m": int(server_m),
            "delay": float(delay),
            "algorithm": name,
        })
        summary_rows.append(stat)

        if not metrics["running_time"]:
            print(f"\nAlgorithm: {name} failed in all runs")
            continue
        print(f"\nAlgorithm: {name} (Averaged over {len(metrics['running_time'])} successful runs)")
        print(f"  avg_makespan          : {stat['running_time_mean']:.4f} ± {stat['running_time_std']:.4f}  (95%CI ± {stat['running_time_ci95']:.4f})")
        print(f"  avg_completion_time   : {stat['avg_completion_time_mean']:.4f} ± {stat['avg_completion_time_std']:.4f}")
        print(f"  avg_waiting_time      : {stat['avg_waiting_time_mean']:.4f} ± {stat['avg_waiting_time_std']:.4f}")
        print(f"  load_variance         : {stat['load_variance_mean']:.4f} ± {stat['load_variance_std']:.4f}")
        print(f"  resource_utilization  : {stat['resource_utilization_mean']:.4f} ± {stat['resource_utilization_std']:.4f}")
        print(f"  edge_ratio            : {stat['edge_ratio_mean']:.4f}")
        print(f"  cloud_ratio           : {stat['cloud_ratio_mean']:.4f}")
        print(f"  avg_efficiency        : {stat['efficiency_mean']:.2f} ms ± {stat['efficiency_std']:.2f}")
        print("  --------------------------------------------------\n")

    stem = f"{dataset}_N{int(task_n)}_S{int(server_m)}_D{int(delay)}_R{int(num_runs)}"
    if save_raw:
        with open(out_path / f"{stem}_raw.json", "w", encoding="utf-8") as f:
            json.dump({
                "dataset": dataset,
                "task_n": int(task_n),
                "server_m": int(server_m),
                "delay": float(delay),
                "num_runs": int(num_runs),
                "algorithm_results": results_summary,
                "algorithm_extremes": algorithm_extremes,
            }, f, indent=2, ensure_ascii=False)

    csv_path = out_path / f"{stem}_summary.csv"
    write_rows_to_csv(summary_rows, csv_path)

    print("\n========== FINAL COMPARISON SUMMARY ==========")
    for row in summary_rows:
        if row["successful_runs"] <= 0:
            continue
        print(f"{row['algorithm']}:")
        print(f"  Average makespan  : {row['running_time_mean']:.4f}")
        print(f"  Average efficiency: {row['efficiency_mean']:.2f} ms")
        print()
    print(f"Saved summary -> {csv_path}")
    print("All experiments completed successfully!\n")
    return summary_rows


def write_rows_to_csv(rows, csv_path):
    if not rows:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    base_cols = ["dataset", "task_n", "server_m", "delay", "algorithm", "successful_runs"]
    metric_cols = []
    for k in METRIC_KEYS:
        metric_cols.extend([f"{k}_mean", f"{k}_std", f"{k}_ci95"])
    cols = base_cols + metric_cols
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_datasets(values):
    if not values or values == ["all"]:
        return list(VALID_DATASETS)
    out = []
    for v in values:
        for part in str(v).replace(",", " ").split():
            if part.lower() == "all":
                return list(VALID_DATASETS)
            out.append(part)
    return out


def build_parser():
    p = argparse.ArgumentParser(description="Edge-cloud scheduling benchmark runner")
    p.add_argument("legacy", nargs="*", help="legacy mode: task_n server_m delay dataset")
    p.add_argument("--algs-file", default="./algs", help="algorithm list file, default ./algs")
    p.add_argument("--num-runs", type=int, default=None, help="number of runs; overrides NUM_RUNS")
    p.add_argument("--out-dir", default="results", help="output directory")
    p.add_argument("--no-raw", action="store_true", help="do not save raw JSON with all run results")
    p.add_argument("--no-pregenerate", action="store_true", help="generate tasks per algorithm to save memory; less fair but lighter")
    p.add_argument("--stop-on-error", action="store_true", help="raise exception on first algorithm error")
    p.add_argument("--scale", action="store_true", help="run scalability grid over datasets/task sizes/server sizes")
    p.add_argument("--datasets", nargs="+", default=["all"], help="datasets: all/eua_dataset/google_cluster_trace/alibaba_cluster_trace")
    p.add_argument("--task-ns", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000], help="task sizes")
    p.add_argument("--server-ms", nargs="+", type=int, default=[5], help="server sizes")
    p.add_argument("--delay", type=float, default=100.0, help="cloud delay")
    return p


def main():
    args = build_parser().parse_args()
    num_runs = int(args.num_runs if args.num_runs is not None else os.environ.get("NUM_RUNS", 50))

    if not args.scale:
        if len(args.legacy) != 4:
            print("用法1: python main.py 500 5 100 google_cluster_trace")
            print("用法2: python main.py --scale --datasets all --task-ns 500 1000 5000 --server-ms 5 --num-runs 10")
            sys.exit(1)
        task_n = int(args.legacy[0])
        server_m = int(args.legacy[1])
        delay = float(args.legacy[2])
        dataset = args.legacy[3]
        run_benchmark(task_n, server_m, delay, dataset, num_runs=num_runs,
                      algs_file=args.algs_file, out_dir=args.out_dir,
                      save_raw=not args.no_raw,
                      continue_on_error=not args.stop_on_error,
                      pre_generate=not args.no_pregenerate)
        return

    all_rows = []
    datasets = parse_datasets(args.datasets)
    grid_out = Path(args.out_dir)
    grid_out.mkdir(parents=True, exist_ok=True)
    print("\n========== SCALABILITY GRID ==========")
    print(f"datasets={datasets}")
    print(f"task_ns={args.task_ns}")
    print(f"server_ms={args.server_ms}")
    print(f"delay={args.delay}, num_runs={num_runs}, algs_file={args.algs_file}")

    for dataset in datasets:
        if dataset not in VALID_DATASETS:
            raise ValueError(f"非法数据集: {dataset}, 应为 {VALID_DATASETS}")
        for server_m in args.server_ms:
            for task_n in args.task_ns:
                rows = run_benchmark(task_n, server_m, args.delay, dataset,
                                     num_runs=num_runs,
                                     algs_file=args.algs_file,
                                     out_dir=grid_out,
                                     save_raw=not args.no_raw,
                                     continue_on_error=not args.stop_on_error,
                                     pre_generate=not args.no_pregenerate)
                all_rows.extend(rows)
                write_rows_to_csv(all_rows, grid_out / "scalability_all_summary.csv")

    write_rows_to_csv(all_rows, grid_out / "scalability_all_summary.csv")
    print(f"\nAll scalability experiments completed. Merged CSV -> {grid_out / 'scalability_all_summary.csv'}")


if __name__ == "__main__":
    main()
