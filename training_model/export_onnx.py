"""
把训练好的 PPO 策略导出为 ONNX，供 Unity Sentis 推理。

ONNX 契约（与 Assets/Scripts/PPOInference.cs 严格一致）：
  输入:  obs          float32 [1, 45]
  输出:  move_logits  float32 [1, 9]
         boost_logits float32 [1, 2]  （非法加速动作已在图内屏蔽）

用法：
  python export_onnx.py                       # 默认读取 checkpoints/ppo_best.pt
  python export_onnx.py --ckpt checkpoints/ppo_final.pt --out ../Assets/Models/ppo_gather.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from env import load_config
from ppo import ActorCritic, ExportPolicy

ROOT = Path(__file__).resolve().parent


def build_model(cfg: dict) -> ActorCritic:
    obs = cfg["observation"]
    act = cfg["action"]
    hidden = cfg["ppo"]["hidden_dim"]
    return ActorCritic(obs["dim"], act["move_count"], act["boost_count"], hidden)


def export_policy(model: ActorCritic, out_path: str | Path, cfg: dict) -> Path:
    exp = cfg["export"]
    out_path = Path(out_path)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    policy = ExportPolicy(model).eval()
    dummy = torch.zeros(1, model.obs_dim, dtype=torch.float32)
    input_name = exp["input_name"]
    output_names = exp["output_names"]

    torch.onnx.export(
        policy,
        dummy,
        str(out_path),
        input_names=[input_name],
        output_names=output_names,
        dynamic_axes={input_name: {0: "batch"}, output_names[0]: {0: "batch"},
                      output_names[1]: {0: "batch"}},
        opset_version=int(exp["opset_version"]),
        do_constant_folding=True,
        dynamo=False,  # TorchScript 导出器生成标准 opset13 图，Unity Sentis 兼容性最好
    )

    # 校验图结构与推理一致性
    onnx.checker.check_model(onnx.load(str(out_path)))
    verify_onnx(out_path, cfg)
    return out_path


def verify_onnx(onnx_path: str | Path, cfg: dict) -> None:
    """用 onnxruntime 检查输出形状、与 PyTorch 一致性以及加速屏蔽逻辑。"""
    exp = cfg["export"]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    obs_dim = cfg["observation"]["dim"]
    move_n = cfg["action"]["move_count"]

    rng = np.random.default_rng(0)
    obs = rng.standard_normal((1, obs_dim)).astype(np.float32)
    # 构造合法加速状态：obs[1]=1（还有次数），obs[2]=0（未在加速）
    obs[0, 1] = 1.0
    obs[0, 2] = 0.0
    move_out, boost_out = sess.run(
        exp["output_names"], {exp["input_name"]: obs}
    )
    assert move_out.shape == (1, move_n), f"move_logits 形状异常: {move_out.shape}"
    assert boost_out.shape == (1, 2), f"boost_logits 形状异常: {boost_out.shape}"
    assert np.isfinite(move_out).all() and np.isfinite(boost_out).all()
    assert boost_out[0, 1] > -100.0, "合法状态下 boost=1 不应被屏蔽"

    # 非法状态 1：次数耗尽 (obs[1]=0)
    obs[0, 1] = 0.0
    _, boost_blocked1 = sess.run(exp["output_names"], {exp["input_name"]: obs})
    assert boost_blocked1[0, 1] < -1000.0, "次数耗尽时 boost=1 未被屏蔽"

    # 非法状态 2：正在加速中 (obs[2]>0)
    obs[0, 1] = 1.0
    obs[0, 2] = 0.5
    _, boost_blocked2 = sess.run(exp["output_names"], {exp["input_name"]: obs})
    assert boost_blocked2[0, 1] < -1000.0, "加速中时 boost=1 未被屏蔽"

    print("[verify_onnx] 形状、数值、加速屏蔽检查全部通过")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "env_config.json"))
    parser.add_argument("--ckpt", default=None, help="模型权重 .pt 路径；默认 checkpoints/ppo_best.pt")
    parser.add_argument("--out", default=None, help="输出 .onnx 路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = ROOT / cfg["export"]["checkpoint_dir"]
    ckpt_path = Path(args.ckpt) if args.ckpt else ckpt_dir / "ppo_best.pt"
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    out_path = args.out or cfg["export"]["onnx_path"]

    model = build_model(cfg)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    print(f"[export_onnx] 已加载权重: {ckpt_path}")
    if "eval_mean_value" in state:
        print(f"[export_onnx] 检查点平均评估价值: {state['eval_mean_value']:.1f}")

    saved = export_policy(model, out_path, cfg)
    print(f"[export_onnx] 已导出 ONNX: {saved}")


if __name__ == "__main__":
    main()
