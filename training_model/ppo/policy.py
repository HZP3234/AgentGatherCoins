"""
PPO 策略网络（Actor-Critic）与 ONNX 导出包装。

动作空间为两个离散头：
  - move_logits : [N, 9]，0=静止，1..8=八方向
  - boost_logits: [N, 2]，0=不加速，1=开启加速

关键约束：非法加速动作（没有剩余次数，或当前正在加速中）必须在
网络输出侧屏蔽为极小 logit，使 argmax 永远合法。这与 Unity
PPOInference.cs 的注释“非法加速动作已在 ONNX 内部屏蔽，直接 argmax 即可”
一致，也保证训练分布与推理分布完全相同。

屏蔽条件来自 obs[1] / obs[2]：
  obs[1] = boost_uses_left / 2  (>0 表示还有次数)
  obs[2] = boost_remaining / 5  (<=0 表示当前未在加速)
  允许加速 <=> obs[1] > 0 且 obs[2] <= 0

屏蔽使用纯算术算子（Greater / LessOrEqual / Cast / Mul / Sub / Add / Concat），
避免 Where/And 等算子在 Unity Sentis 上的兼容性风险。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

BOOST_BLOCK = -1e4  # softmax 后 exp(-1e4)=0，等价于硬屏蔽


def mask_boost_logits(boost_logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """把非法的 boost=1 的 logit 压到 BOOST_BLOCK，返回 [N, 2]。"""
    has_uses = (obs[:, 1:2] > 0.0).to(boost_logits.dtype)
    idle = (obs[:, 2:3] <= 0.0).to(boost_logits.dtype)
    allowed = has_uses * idle  # 1.0 = 可加速, 0.0 = 禁止
    penalty = (1.0 - allowed) * BOOST_BLOCK
    blocked = boost_logits[:, 1:2] + penalty
    return torch.cat([boost_logits[:, :1], blocked], dim=1)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, move_count: int, boost_count: int, hidden_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.move_count = move_count
        self.boost_count = boost_count
        self.features = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.move_head = nn.Linear(hidden_dim, move_count)
        self.boost_head = nn.Linear(hidden_dim, boost_count)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            nn.init.constant_(module.bias, 0.0)
        # 价值头增益稍小，避免初期 value 估计过大
        if isinstance(module, nn.Linear) and module.out_features == 1:
            nn.init.orthogonal_(module.weight, gain=0.5)

    def actor(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(obs)
        move_logits = self.move_head(h)
        boost_logits = mask_boost_logits(self.boost_head(h), obs)
        return move_logits, boost_logits

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.features(obs)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        move_logits, boost_logits = self.actor(obs)
        move_dist = Categorical(logits=move_logits)
        boost_dist = Categorical(logits=boost_logits)
        if deterministic:
            move = move_dist.probs.argmax(dim=-1)
            boost = boost_dist.probs.argmax(dim=-1)
        else:
            move = move_dist.sample()
            boost = boost_dist.sample()
        log_prob = move_dist.log_prob(move) + boost_dist.log_prob(boost)
        entropy = move_dist.entropy() + boost_dist.entropy()
        return move, boost, log_prob, entropy, self.value(obs)

    def evaluate(self, obs: torch.Tensor, move: torch.Tensor, boost: torch.Tensor):
        move_logits, boost_logits = self.actor(obs)
        move_dist = Categorical(logits=move_logits)
        boost_dist = Categorical(logits=boost_logits)
        log_prob = move_dist.log_prob(move) + boost_dist.log_prob(boost)
        entropy = move_dist.entropy() + boost_dist.entropy()
        value = self.value(obs)
        return log_prob, value, entropy


class ExportPolicy(nn.Module):
    """仅包含确定性推理所需的策略前向，输出与 PPOInference.cs 完全匹配。

    输入:  obs          [1, 45] float32
    输出:  move_logits  [1, 9]  float32
           boost_logits [1, 2]  float32（非法加速已屏蔽）
    """

    def __init__(self, model: ActorCritic):
        super().__init__()
        self.features = model.features
        self.move_head = model.move_head
        self.boost_head = model.boost_head

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(obs)
        move_logits = self.move_head(h)
        boost_logits = mask_boost_logits(self.boost_head(h), obs)
        return move_logits, boost_logits
