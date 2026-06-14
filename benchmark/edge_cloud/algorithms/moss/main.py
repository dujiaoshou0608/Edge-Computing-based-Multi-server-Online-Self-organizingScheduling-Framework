import os
from .moss_core import MOSSOptimizer


def get_idx_list(task_list, dataset, delay, server_m=None):
    """
    MOSS scheduling interface for the edge-cloud benchmark.

    Returns:
        edge_task_list: rows in the form [task_features..., server_id]
        cloud_task_list: rows in the form [task_features...]
    """
    if len(task_list) == 0:
        return [], []

    if server_m is None:
        server_m = int(os.environ.get("EDGE_SERVER_M", 5))
    server_m = int(server_m)

    optimizer = MOSSOptimizer(
        dataset=dataset,
        n_servers=server_m,
        cloud_delay=delay,
        target_utilization=float(os.environ.get("DYNAMOSS_TARGET_UTIL", 0.72)),
        v_min=float(os.environ.get("DYNAMOSS_V_MIN", 0.30)),
        v_max=float(os.environ.get("DYNAMOSS_V_MAX", 6.0)),
        lambda_v=float(os.environ.get("DYNAMOSS_LAMBDA_V", 1.0)),
        top_k=int(os.environ["DYNAMOSS_TOP_K"]) if "DYNAMOSS_TOP_K" in os.environ else None,
        cloud_gate_ratio=float(os.environ.get("DYNAMOSS_CLOUD_GATE", 1.08)),
        cloud_gate_ratio_over_target=float(os.environ.get("DYNAMOSS_CLOUD_GATE_OVER", 0.92)),
        target_edge_ratio=float(os.environ.get("DYNAMOSS_TARGET_EDGE_RATIO", 0.68)),
        min_edge_ratio=float(os.environ.get("DYNAMOSS_MIN_EDGE_RATIO", 0.45)),
        cloud_delay_weight=float(os.environ.get("DYNAMOSS_CLOUD_DELAY_WEIGHT", 1.0)),
    )

    return optimizer.schedule(task_list)
