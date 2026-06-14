import torch
import numpy as np

from algorithms.psnet.config import load_pkl, pkl_parser
from algorithms.psnet.psnet import model_init, score_handler, decision_handler


def sampling(task_list, cfg, dataset):
    """Run the trained PSNet model and split tasks into edge and cloud lists."""
    torch.cuda.empty_cache()

    device = torch.device(
        f'cuda:{cfg.cuda_dv}'
        if cfg.type == 'gpu' and torch.cuda.is_available()
        else 'cpu'
    )

    cfg.input_dim = task_list.shape[-1]

    psnet = model_init(cfg, device, dataset, 'test')

    task_tensor = torch.tensor(
        task_list,
        dtype=torch.float32,
        device=device
    )

    if task_tensor.dim() == 2:
        task_tensor = task_tensor.unsqueeze(0)

    edge_idx_list, _ = psnet.act_net_1(task_tensor, device)
    cloud_idx_list, _ = psnet.act_net_2(task_tensor, device)

    final_seq = score_handler(edge_idx_list, cloud_idx_list)

    edge_task_list, cloud_task_list = decision_handler(
        task_tensor.tolist(),
        final_seq,
        edge_idx_list.tolist(),
        cloud_idx_list.tolist()
    )

    return (
        np.array(edge_task_list[0]),
        np.array(cloud_task_list[0])
    )


def get_idx_list(task_list, dataset, delay):
    """Load PSNet configuration and return the scheduling result."""
    cfg = load_pkl(pkl_parser().path)
    cfg.input_dim = task_list.shape[-1]

    return sampling(task_list, cfg, dataset)
