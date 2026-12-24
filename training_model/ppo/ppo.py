"""PPO（Proximal Policy Optimization）算法实现，双离散动作头 + GAE。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .policy import ActorCritic


@dataclass
class PPOConfig:
    num_envs: int = 16
    rollout_steps: int = 2048
    total_timesteps: int = 1_500_000
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 3e-4
    epochs: int = 10
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    seed: int = 42


class RolloutBuffer:
    """存储 (rollout_steps, num_envs) 的采样数据并计算 GAE / Returns。"""

    def __init__(self, rollout_steps: int, num_envs: int, obs_dim: int):
        self.n_steps = rollout_steps
        self.num_envs = num_envs
        shape = (rollout_steps, num_envs)
        self.obs = np.zeros(shape + (obs_dim,), dtype=np.float32)
        self.move = np.zeros(shape, dtype=np.int64)
        self.boost = np.zeros(shape, dtype=np.int64)
        self.log_prob = np.zeros(shape, dtype=np.float32)
        self.reward = np.zeros(shape, dtype=np.float32)
        self.done = np.zeros(shape, dtype=np.float32)
        self.value = np.zeros(shape, dtype=np.float32)
        self.advantages = np.zeros(shape, dtype=np.float32)
        self.returns = np.zeros(shape, dtype=np.float32)

    def compute_gae(self, last_values: np.ndarray, gamma: float, lam: float) -> None:
        gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            next_values = last_values if t == self.n_steps - 1 else self.value[t + 1]
            nonterminal = 1.0 - self.done[t]
            delta = self.reward[t] + gamma * next_values * nonterminal - self.value[t]
            gae = delta + gamma * lam * nonterminal * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.value

    def flatten(self):
        n = self.n_steps * self.num_envs
        return (
            self.obs.reshape(n, -1),
            self.move.reshape(n),
            self.boost.reshape(n),
            self.log_prob.reshape(n),
            self.advantages.reshape(n),
            self.returns.reshape(n),
        )


class PPO:
    def __init__(self, model: ActorCritic, cfg: PPOConfig, device: str = "cpu"):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.optimizer = optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        torch.manual_seed(cfg.seed)

    @torch.no_grad()
    def last_values(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.model.value(x).cpu().numpy()

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        cfg = self.cfg
        obs, move, boost, old_lp, adv, ret = buffer.flatten()
        n = obs.shape[0]

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        move_t = torch.as_tensor(move, dtype=torch.long, device=self.device)
        boost_t = torch.as_tensor(boost, dtype=torch.long, device=self.device)
        old_lp_t = torch.as_tensor(old_lp, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        stats = {"pg_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0, "updates": 0}
        mb = min(cfg.minibatch_size, n)

        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                new_lp, new_v, entropy = self.model.evaluate(
                    obs_t[idx], move_t[idx], boost_t[idx]
                )
                log_ratio = new_lp - old_lp_t[idx]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_v - ret_t[idx]) ** 2).mean()
                loss = pg_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["pg_loss"] += pg_loss.item()
                    stats["value_loss"] += value_loss.item()
                    stats["entropy"] += entropy.mean().item()
                    stats["approx_kl"] += (
                        torch.exp(-log_ratio) - 1.0 + log_ratio
                    ).mean().item()
                    stats["clip_frac"] += (
                        ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
                    )
                    stats["updates"] += 1

        k = max(1, stats.pop("updates"))
        return {key: val / k for key, val in stats.items()}
