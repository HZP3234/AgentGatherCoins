"""
与 Unity Assets/Scripts/RLGameController.cs 逐帧对齐的“收集金币”强化学习环境。

对齐要点（任何改动必须同步 Unity 侧与 config/env_config.json）：
  - 场地 XZ ∈ [-32, 32]，固定步长 dt = 0.1s，一局 120s（1200 步）
  - 金币每 5s 生成 1 个、存活 15s；大/中/小 = 150/100/50，概率 1:2:4
  - 脏物每 10s 生成 1 个、存活 20s，碰到扣 150
  - 小球速度 10，无跳跃；加速持续 5s、速度 20、一局最多 2 次
  - 拾取半径为 2.5（XZ 平面圆形距离）
  - 观测 45 维、动作 (move ∈ [0, 8], boost ∈ [0, 1])，编码顺序见 build_observation()

Step 内的执行顺序与 RLGameController.Step() 完全一致：
  1) 构造观测（推理在智能体外完成）
  2) 加速技能判定
  3) 移动 + 边界裁剪
  4) 加速剩余时间递减
  5) 物体寿命递减并移除过期物体（先金币后脏物）
  6) 定时动态生成（先金币后脏物）
  7) 碰撞结算（先金币后脏物，镜像 C# 的 || 短路行为）
  8) 时间推进与终止判定.......
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "env_config.json"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class _Item:
    kind: int                 # 0=大金币, 1=中金币, 2=小金币, 3=脏物
    pos: np.ndarray           # XZ 平面坐标, shape (2,), float32
    life: float               # 剩余存活时间
    value: float              # 价值（脏物为负）


class GatherEnv:
    """单环境，逻辑与 Unity RLGameController.Step 一一对应。"""

    def __init__(self, cfg: dict | None = None, seed: int | None = None):
        self.cfg = cfg if cfg is not None else load_config()
        self._parse_cfg()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _parse_cfg(self) -> None:
        ep = self.cfg["episode"]
        coin = self.cfg["coin"]
        dirt = self.cfg["dirt"]
        ag = self.cfg["agent"]
        obs = self.cfg["observation"]
        act = self.cfg["action"]
        rew = self.cfg["reward"]

        self.half = float(ep["half_size"])
        self.dt = float(ep["dt"])
        self.duration = float(ep["duration"])
        self.max_steps = int(ep["max_steps"])
        self.pickup_radius = float(ep["pickup_radius"])

        self.coin_interval = float(coin["spawn_interval"])
        self.coin_lifetime = float(coin["lifetime"])
        self.coin_values = [float(v) for v in coin["values"]]
        self.coin_prob_ratio = [float(p) for p in coin["prob_ratio"]]
        self.coin_prob_total = sum(self.coin_prob_ratio)
        self.coin_slots = int(coin["slots"])

        self.dirt_interval = float(dirt["spawn_interval"])
        self.dirt_lifetime = float(dirt["lifetime"])
        self.dirt_penalty = float(dirt["penalty"])
        self.dirt_slots = int(dirt["slots"])

        self.speed = float(ag["speed"])
        self.boost_speed = float(ag["boost_speed"])
        self.boost_duration = float(ag["boost_duration"])
        self.boost_max_uses = int(ag["boost_max_uses"])

        self.obs_dim = int(obs["dim"])
        self.global_dim = int(obs["global_dim"])
        self.coin_slot_dim = int(obs["coin_slot_dim"])
        self.dirt_slot_dim = int(obs["dirt_slot_dim"])

        self.move_count = int(act["move_count"])
        self.boost_count = int(act["boost_count"])
        self.move_dirs = np.asarray(act["move_directions_xz"], dtype=np.float32)

        self.reward_scale = float(rew["scale"])

        assert self.obs_dim == (
            self.global_dim
            + self.coin_slots * self.coin_slot_dim
            + self.dirt_slots * self.dirt_slot_dim
        ), "观测维度与槽位配置不一致"
        assert len(self.move_dirs) == self.move_count == 9
        assert len(self.coin_values) == 3

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # GameManager.OnReadyClick：在 [-half, half] 内随机生成小球
        self.agent_pos = self.rng.uniform(-self.half, self.half, size=2).astype(np.float32)
        self.boost_remaining = 0.0
        self.boost_uses_left = self.boost_max_uses
        self.coin_timer = 0.0
        self.dirt_timer = 0.0
        self.elapsed = 0.0
        self.steps = 0
        self.total_value = 0.0
        self.coins: list[_Item] = []
        self.dirts: list[_Item] = []
        self.done = False
        return self.build_observation()

    def build_observation(self) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0] = max(0.0, (self.duration - self.elapsed) / self.duration)
        obs[1] = self.boost_uses_left / float(self.boost_max_uses)
        obs[2] = self.boost_remaining / self.boost_duration
        obs[3] = self.agent_pos[0] / self.half
        obs[4] = self.agent_pos[1] / self.half

        base = self.global_dim
        for i, c in enumerate(self.coins[: self.coin_slots]):
            off = base + i * self.coin_slot_dim
            obs[off + 0] = 1.0
            obs[off + 1] = (c.pos[0] - self.agent_pos[0]) / self.half
            obs[off + 2] = (c.pos[1] - self.agent_pos[1]) / self.half
            obs[off + 3 + c.kind] = 1.0  # one-hot 大/中/小
            obs[off + 6] = c.life / self.coin_lifetime

        d_base = base + self.coin_slots * self.coin_slot_dim
        for i, d in enumerate(self.dirts[: self.dirt_slots]):
            off = d_base + i * self.dirt_slot_dim
            obs[off + 0] = 1.0
            obs[off + 1] = (d.pos[0] - self.agent_pos[0]) / self.half
            obs[off + 2] = (d.pos[1] - self.agent_pos[1]) / self.half
            obs[off + 3] = d.life / self.dirt_lifetime
        return obs

    def step(self, move: int, boost: int) -> tuple[np.ndarray, float, bool, dict]:
        obs = self.build_observation()
        prev_value = self.total_value

        # 2) 加速技能：boost==1 且尚有次数且当前未在加速中
        if boost == 1 and self.boost_uses_left > 0 and self.boost_remaining <= 0.0:
            self.boost_remaining = self.boost_duration
            self.boost_uses_left -= 1

        # 3) 移动（无跳跃，平面边界裁剪）
        spd = self.boost_speed if self.boost_remaining > 0.0 else self.speed
        m = int(np.clip(move, 0, self.move_count - 1))
        self.agent_pos = np.clip(
            self.agent_pos + self.move_dirs[m] * spd * self.dt,
            -self.half,
            self.half,
        )

        # 4) 加速剩余时间递减
        if self.boost_remaining > 0.0:
            self.boost_remaining = max(0.0, self.boost_remaining - self.dt)

        # 5) 物体寿命递减 & 移除过期物体（顺序与 Unity 一致）
        self._tick_lifetime(self.coins, self.dt)
        self._tick_lifetime(self.dirts, self.dt)

        # 6) 定时动态生成（金币先于脏物）
        self.coin_timer += self.dt
        while self.coin_timer >= self.coin_interval - 1e-6:
            self.coin_timer -= self.coin_interval
            self._spawn_coin()
        self.dirt_timer += self.dt
        while self.dirt_timer >= self.dirt_interval - 1e-6:
            self.dirt_timer -= self.dirt_interval
            self._spawn_dirt()

        # 7) 碰撞结算（镜像 Unity: if (ResolvePickups(coins) || ResolvePickups(dirts))）
        r2 = self.pickup_radius * self.pickup_radius
        got_coin = self._resolve_pickups(self.coins, r2)
        if got_coin:
            self._resolve_pickups(self.dirts, r2)

        # 8) 时间推进与终止判定
        self.elapsed += self.dt
        self.steps += 1
        if self.elapsed >= self.duration - 1e-6 or self.steps >= self.max_steps:
            self.done = True

        raw_reward = self.total_value - prev_value
        reward = raw_reward * self.reward_scale
        info = {"raw_reward": raw_reward, "total_value": self.total_value}
        return obs, reward, self.done, info

    def _spawn_coin(self) -> None:
        r = float(self.rng.random()) * self.coin_prob_total
        acc = 0.0
        kind = 2
        for k, p in enumerate(self.coin_prob_ratio):
            acc += p
            if r < acc:
                kind = k
                break
        pos = self.rng.uniform(-self.half, self.half, size=2).astype(np.float32)
        self.coins.append(_Item(kind, pos, self.coin_lifetime, self.coin_values[kind]))

    def _spawn_dirt(self) -> None:
        pos = self.rng.uniform(-self.half, self.half, size=2).astype(np.float32)
        self.dirts.append(_Item(3, pos, self.dirt_lifetime, self.dirt_penalty))

    @staticmethod
    def _tick_lifetime(items: list[_Item], dt: float) -> None:
        for i in range(len(items) - 1, -1, -1):
            items[i].life -= dt
            if items[i].life <= 1e-6:
                del items[i]

    def _resolve_pickups(self, items: list[_Item], r2: float) -> bool:
        changed = False
        for i in range(len(items) - 1, -1, -1):
            dx = items[i].pos[0] - self.agent_pos[0]
            dz = items[i].pos[1] - self.agent_pos[1]
            if dx * dx + dz * dz <= r2:
                self.total_value += items[i].value
                del items[i]
                changed = True
        return changed


class VectorEnv:
    """并行运行多个独立 GatherEnv，供 PPO 批量采样。done 时自动重置。"""

    def __init__(self, num_envs: int, cfg: dict | None = None, base_seed: int = 42):
        self.cfg = cfg if cfg is not None else load_config()
        self.num_envs = num_envs
        self.base_seed = base_seed
        self.envs = [GatherEnv(self.cfg, seed=base_seed + i * 1009) for i in range(num_envs)]
        self.obs_dim = self.envs[0].obs_dim
        self.episode_values: list[float] = []
        self.obs = np.stack([e.reset(seed=base_seed + i * 1009) for i, e in enumerate(self.envs)])

    def reset(self) -> np.ndarray:
        self.obs = np.stack(
            [e.reset(seed=self.base_seed + i * 1009) for i, e in enumerate(self.envs)]
        )
        return self.obs

    def step(self, moves: np.ndarray, boosts: np.ndarray):
        obs, rewards, dones, infos = [], [], [], []
        for i, e in enumerate(self.envs):
            o, r, d, info = e.step(int(moves[i]), int(boosts[i]))
            if d:
                self.episode_values.append(float(info["total_value"]))
                o = e.reset()  # 保持 RNG 连续性，避免每局相同地图
            obs.append(o)
            rewards.append(r)
            dones.append(d)
            infos.append(info)
        self.obs = np.asarray(obs, dtype=np.float32)
        return (
            self.obs,
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            infos,
        )
