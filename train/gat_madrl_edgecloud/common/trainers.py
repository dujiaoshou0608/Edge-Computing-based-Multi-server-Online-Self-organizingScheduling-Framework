# -*- coding: utf-8 -*-
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .env import DPTORAEnv, GATMAEnv
from .networks import PriorityAwareActor, CooperativeGATActor, ValueNet


def _discounted_returns(rewards, dones, values, gamma=0.99, lam=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    lastgaelam = 0.0
    vals = np.asarray(values + [0.0], dtype=np.float32)
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * vals[t+1] * next_nonterminal - vals[t]
        lastgaelam = delta + gamma * lam * next_nonterminal * lastgaelam
        adv[t] = lastgaelam
    ret = adv + vals[:-1]
    return ret.astype(np.float32), adv.astype(np.float32)


def _select_episode_tasks(raw_tasks, args, ep):
    """Return one benchmark-aligned task window for the current episode.

    DataGenerator returns [samples, task_n, 8].  Training should use one
    sampled window per episode, exactly like HTL-MOSS-style training data.
    If a flat [N, 8] array is provided, we take a random contiguous window.
    """
    arr = np.asarray(raw_tasks, dtype=np.float32)
    task_n = int(getattr(args, "task_n", 256))
    if arr.ndim == 3:
        if arr.shape[0] == 0:
            raise RuntimeError("empty raw task pool")
        # cycle first for determinism, plus seed-controlled shuffle effect from caller
        idx = (int(ep) - 1) % arr.shape[0]
        return arr[idx, :min(task_n, arr.shape[1]), :]
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    if len(arr) <= task_n:
        return arr
    start = np.random.randint(0, len(arr) - task_n + 1)
    return arr[start:start+task_n]


def _train_ppo_style(raw_tasks, args, device, algo='dptora'):
    probe_tasks = _select_episode_tasks(raw_tasks, args, 1)
    env0 = DPTORAEnv(probe_tasks, server_m=args.server_m, delay=args.delay) if algo == 'dptora' else GATMAEnv(probe_tasks, server_m=args.server_m, delay=args.delay)
    if algo == 'dptora':
        actor = PriorityAwareActor(obs_dim=env0.obs_dim, hidden_dim=args.hidden_dim).to(device)
    else:
        actor = CooperativeGATActor(node_dim=env0.node_dim, hidden_dim=args.gat_hidden_dim, heads=args.gat_heads).to(device)
    critic = ValueNet(env0.global_dim, hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
    best_score = -1e18; best_state = None; rewards_hist=[]

    for ep in range(1, args.episodes + 1):
        episode_tasks = _select_episode_tasks(raw_tasks, args, ep)
        env = DPTORAEnv(episode_tasks, server_m=args.server_m, delay=args.delay) if algo == 'dptora' else GATMAEnv(episode_tasks, server_m=args.server_m, delay=args.delay)
        obs, glob = env.reset(); done=False
        obs_list=[]; glob_list=[]; act_list=[]; logp_list=[]; rew_list=[]; done_list=[]; val_list=[]
        ep_reward=0.0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            glob_t = torch.as_tensor(glob, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits = actor(obs_t)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)
                val = critic(glob_t)
            (next_obs, next_glob), reward, done, _ = env.step(int(act.item()))
            obs_list.append(obs.astype(np.float32)); glob_list.append(glob.astype(np.float32)); act_list.append(int(act.item())); logp_list.append(float(logp.item())); rew_list.append(float(reward)); done_list.append(float(done)); val_list.append(float(val.item()))
            ep_reward += float(reward); obs, glob = next_obs, next_glob
        returns, adv = _discounted_returns(rew_list, done_list, val_list, args.gamma, args.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs_t = torch.as_tensor(np.asarray(obs_list), dtype=torch.float32, device=device)
        glob_t = torch.as_tensor(np.asarray(glob_list), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.asarray(act_list), dtype=torch.long, device=device)
        old_logp_t = torch.as_tensor(np.asarray(logp_list), dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
        n = len(act_list); idxs = np.arange(n)
        for _ in range(args.ppo_epochs):
            np.random.shuffle(idxs)
            bs = max(1, min(args.batch_size, n))
            for st in range(0, n, bs):
                ids = idxs[st:st+bs]
                logits = actor(obs_t[ids])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[ids])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - old_logp_t[ids])
                surr1 = ratio * adv_t[ids]
                surr2 = torch.clamp(ratio, 1-args.clip_eps, 1+args.clip_eps) * adv_t[ids]
                actor_loss = -torch.min(surr1, surr2).mean() - args.entropy_coef * entropy
                value = critic(glob_t[ids])
                value_loss = F.mse_loss(value, ret_t[ids])
                loss = actor_loss + args.value_coef * value_loss
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()), args.max_grad_norm); opt.step()
        metrics = env.metrics()
        score = -(metrics['avg_completion'] + 0.5*metrics['avg_waiting'] + 0.02*metrics['makespan'] + 8.0*metrics['load_variance'])
        rewards_hist.append(ep_reward)
        if score > best_score:
            best_score = score; best_state = copy.deepcopy(actor.state_dict())
        if ep % max(1, int(getattr(args,'log_interval', 20))) == 0 or ep == 1:
            print(f"[{algo.upper()}] ep={ep:04d} reward={ep_reward:8.3f} avg10={np.mean(rewards_hist[-10:]):8.3f} score={score:8.3f} makespan={metrics['makespan']:.2f} avgC={metrics['avg_completion']:.2f} wait={metrics['avg_waiting']:.2f} load={metrics['load_variance']:.4f} util={metrics['resource_utilization']:.4f} edge={metrics['edge_ratio']:.3f} cloud={metrics['cloud_ratio']:.3f}")
    if algo == 'dptora':
        return {'actor_state_dict': best_state or actor.state_dict(), 'actor_type':'priority_actor', 'obs_dim':env0.obs_dim, 'global_dim':env0.global_dim, 'hidden_dim':args.hidden_dim, 'server_m':args.server_m, 'delay':args.delay}
    return {'actor_state_dict': best_state or actor.state_dict(), 'actor_type':'cooperative_gat', 'node_dim':env0.node_dim, 'global_dim':env0.global_dim, 'gat_hidden_dim':args.gat_hidden_dim, 'gat_heads':args.gat_heads, 'server_m':args.server_m, 'delay':args.delay}


def train_dptora(raw_tasks, args, device):
    return _train_ppo_style(raw_tasks, args, device, algo='dptora')


def train_gat_madrl(raw_tasks, args, device):
    return _train_ppo_style(raw_tasks, args, device, algo='gat_madrl')
