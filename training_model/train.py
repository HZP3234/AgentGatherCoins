"""
PPO 训练入口：收集金币场景（与 Unity RLGameController.cs 逐帧对齐）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from env import GatherEnv, VectorEnv, load_config
from export_onnx import build_model, export_policy
from ppo import PPO, PPOConfig, RolloutBuffer

ROOT = Path(__file__).resolve().parent


def evaluate(model: torch.nn.Module, cfg: dict, n_episodes: int = 12,
             base_seed: int = 900000, device: str = "cpu") -> dict[str, float]:
    """确定性策略评估，返回原始总价值的均值/标准差/最小/最大。"""
    env = GatherEnv(cfg)
    values = []
    for ep in range(n_episodes):
        obs = env.reset(seed=base_seed + ep)
        done = False
        while not done:
            x = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                move, boost, *_ = model.act(x, deterministic=True)
            obs, _, done, info = env.step(int(move.item()), int(boost.item()))
        values.append(float(info["total_value"]))
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "env_config.json"))
    parser.add_argument("--timesteps", type=int, default=None, help="覆盖总训练步数")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--no-export", action="store_true", help="训练后不导出 ONNX")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ppo_cfg_dict = dict(cfg["ppo"])
    if args.timesteps is not None:
        ppo_cfg_dict["total_timesteps"] = args.timesteps
    if args.seed is not None:
        ppo_cfg_dict["seed"] = args.seed
    valid_fields = set(PPOConfig.__dataclass_fields__.keys())
    ppo_cfg = PPOConfig(**{k: v for k, v in ppo_cfg_dict.items() if k in valid_fields})

    obs_dim = cfg["observation"]["dim"]
    ckpt_dir = ROOT / cfg["export"]["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    model = build_model(cfg)
    agent = PPO(model, ppo_cfg, device=args.device)

    if args.eval_only:
        ckpt_path = Path(args.ckpt) if args.ckpt else ckpt_dir / "ppo_best.pt"
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        res = evaluate(model, cfg, ppo_cfg_dict.get("eval_episodes", 12), device=args.device)
        print(f"[eval] {ckpt_path} -> 平均总价值 {res['mean']:.1f} ± {res['std']:.1f} "
              f"(min {res['min']:.0f}, max {res['max']:.0f})")
        return

    vec = VectorEnv(ppo_cfg.num_envs, cfg=cfg, base_seed=ppo_cfg.seed)
    buffer = RolloutBuffer(ppo_cfg.rollout_steps, ppo_cfg.num_envs, obs_dim)
    total = ppo_cfg.total_timesteps
    eval_every = max(ppo_cfg.rollout_steps * ppo_cfg.num_envs, total // 10)
    ckpt_every = max(ppo_cfg.rollout_steps * ppo_cfg.num_envs, ppo_cfg_dict.get("checkpoint_every", 150000))

    timesteps = 0
    iteration = 0
    best_eval = -1e18
    t0 = time.time()
    history: list[dict] = []

    print(f"[train] 开始训练 | timesteps={total} | num_envs={ppo_cfg.num_envs} | "
          f"rollout={ppo_cfg.rollout_steps} | device={args.device}", flush=True)

    while timesteps < total:
        # ---- 采样 ----
        for t in range(ppo_cfg.rollout_steps):
            obs_t = torch.as_tensor(vec.obs, dtype=torch.float32, device=args.device)
            with torch.no_grad():
                move, boost, log_prob, _, value = agent.model.act(obs_t)
            buffer.obs[t] = vec.obs
            buffer.move[t] = move.cpu().numpy()
            buffer.boost[t] = boost.cpu().numpy()
            buffer.log_prob[t] = log_prob.cpu().numpy()
            buffer.value[t] = value.cpu().numpy()

            next_obs, rewards, dones, _ = vec.step(
                move.cpu().numpy(), boost.cpu().numpy()
            )
            buffer.reward[t] = rewards
            buffer.done[t] = dones
            vec.obs = next_obs
            timesteps += ppo_cfg.num_envs

        # ---- GAE & 更新 ----
        last_val = agent.last_values(vec.obs)
        buffer.compute_gae(last_val, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        stats = agent.update(buffer)
        iteration += 1

        if iteration % 10 == 0 or timesteps >= total:
            ep_vals = vec.episode_values[-200:]
            ep_mean = float(np.mean(ep_vals)) if ep_vals else 0.0
            elapsed = time.time() - t0
            print(
                f"[train] step={timesteps:>9}/{total} | iter={iteration:>4} | "
                f"episode_value={ep_mean:>7.1f} | pg={stats['pg_loss']:+.4f} | "
                f"vf={stats['value_loss']:.4f} | ent={stats['entropy']:.3f} | "
                f"kl={stats['approx_kl']:.4f} | clip={stats['clip_frac']:.3f} | "
                f"{elapsed:.0f}s",
                flush=True,
            )

        # ---- 评估与保存 ----
        if timesteps >= eval_every or timesteps >= total:
            res = evaluate(model, cfg, ppo_cfg_dict.get("eval_episodes", 12), device=args.device)
            record = {"timesteps": timesteps, "eval": res, **stats}
            history.append(record)
            print(
                f"[eval]  step={timesteps:>9} | 平均总价值={res['mean']:.1f} ± {res['std']:.1f} "
                f"| min={res['min']:.0f} max={res['max']:.0f}",
                flush=True,
            )
            ckpt = {
                "model_state_dict": model.state_dict(),
                "timesteps": timesteps,
                "eval_mean_value": res["mean"],
                "config": cfg,
            }
            torch.save(ckpt, ckpt_dir / "ppo_latest.pt")
            if res["mean"] > best_eval:
                best_eval = res["mean"]
                torch.save(ckpt, ckpt_dir / "ppo_best.pt")
                print(f"[save] 新最佳模型 -> {ckpt_dir / 'ppo_best.pt'} ({best_eval:.1f})", flush=True)
            eval_every += max(ppo_cfg.rollout_steps * ppo_cfg.num_envs, total // 10)

        if timesteps >= ckpt_every and timesteps < total:
            torch.save(
                {"model_state_dict": model.state_dict(), "timesteps": timesteps, "config": cfg},
                ckpt_dir / f"ppo_step_{timesteps}.pt",
            )
            ckpt_every += ppo_cfg_dict.get("checkpoint_every", 150000)

    with open(ckpt_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    # 加载最佳模型导出 ONNX
    best = torch.load(ckpt_dir / "ppo_best.pt", map_location="cpu")
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    print(f"[train] 训练完成，最佳评估总价值 = {best_eval:.1f}", flush=True)
    if not args.no_export:
        saved = export_policy(model, cfg["export"]["onnx_path"], cfg)
        print(f"[train] 已导出 ONNX -> {saved}", flush=True)


if __name__ == "__main__":
    main()
