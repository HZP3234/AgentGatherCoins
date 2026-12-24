# 收集金币 · PPO 强化学习训练（Unity Sentis 推理）

Python 侧使用 **PPO（Proximal Policy Optimization）** 训练智能体在 120 秒内收集尽可能多的金币价值，训练好的策略导出为 **ONNX**，供 Unity 侧 `PPOInference.cs`（Sentis）直接推理。

本目录与 Unity 现有脚本 **逐帧对齐**：
- `Assets/Scripts/RLGameController.cs`（动态场景、观测编码、步进顺序）
- `Assets/Scripts/PPOInference.cs`（ONNX 输入/输出契约）
- `Assets/Scripts/GameManager.cs`（对局流程）

---

## 1. 规则与场景（config/env_config.json）

| 项目 | 参数 |
|---|---|
| 场地 | XZ ∈ [-32, 32]，固定步长 `dt=0.1s`，一局 `120s`（1200 步） |
| 金币 | 大 150 / 中 100 / 小 50，概率 1:2:4；每 5s 生成 1 个，存活 15s 后消失 |
| 脏物 | 每 10s 生成 1 个，存活 20s 后消失，碰到扣 150 |
| 小球 | 速度 10，无跳跃，拾取半径 2.5 |
| 加速技能 | 持续 5s，速度提升至 20，一局最多 2 次 |
| 目标 | 120s 内最大化累计价值 |

> 修改规则时须同步 `config/env_config.json` 与 `RLGameController.cs` 中的常量。

---

## 2. 观测与动作空间

**观测 `obs`: 45 维 float32**（与 `RLGameController.BuildObservation()` 完全一致）

- `obs[0..4]` 全局量：剩余时间比例、剩余加速次数比例、加速剩余时间比例、小球 X/32、小球 Z/32
- `obs[5..32]` 4 个金币槽位，每槽 7 维：`存在标志(0/1)`、`相对X/32`、`相对Z/32`、`one-hot(大/中/小) 3 维`、`剩余寿命/15`
- `obs[33..44]` 3 个脏物槽位，每槽 4 维：`存在标志(0/1)`、`相对X/32`、`相对Z/32`、`剩余寿命/20`

**动作：两个离散头**
- `move_logits [1, 9]`：0=静止，1..8=八方向（顺序与 `RLGameController.MoveDirs` 一致）
- `boost_logits [1, 2]`：0=不加速，1=开启加速

**非法加速屏蔽（ONNX 内部完成）**：当 `obs[1] <= 0`（次数耗尽）或 `obs[2] > 0`（已在加速中）时，将 `boost=1` 的 logit 压到 `-1e4`，因此 Unity 侧直接 `argmax` 即可，无需额外判断。训练与推理使用同一屏蔽函数，保证分布一致。

---

## 3. 目录结构

```
training_model/
├── config/env_config.json    # 场景/规则/超参/导出配置（单一数据源）
├── env/gather_env.py         # GatherEnv（单环境）+ VectorEnv（并行采样）
├── ppo/policy.py             # ActorCritic + ExportPolicy + 加速屏蔽
├── ppo/ppo.py                # PPOConfig + RolloutBuffer(GAE) + PPO 更新
├── train.py                  # 训练入口、评估、检查点、自动导出
├── export_onnx.py            # 独立导出 + ONNX 校验
├── requirements.txt
└── checkpoints/              # ppo_best.pt / ppo_latest.pt / train_history.json
```

---

## 4. 环境安装与运行

推荐使用已有的 `training-model` conda 环境（Python 3.12）：

```powershell
$py = 'C:\Users\lenovo\.conda\envs\training-model\python.exe'
& $py -m pip install -r requirements.txt
```

**训练（默认 150 万步，结束后自动导出最佳模型到 ONNX）**

```powershell
Set-Location 'd:\Unity\project\AgentGatherCoins\training_model'
& $py train.py
```

**快速试跑 / 仅评估 / 单独导出**

```powershell
& $py train.py --timesteps 100000          # 缩短训练步数
& $py train.py --eval-only                 # 评估 checkpoints/ppo_best.pt
& $py export_onnx.py                       # 从 ppo_best.pt 单独导出 ONNX
```

导出目标由 `config/env_config.json` 的 `export.onnx_path` 指定，默认：
`../Assets/Models/ppo_gather.onnx`（即 `Assets/Models/ppo_gather.onnx`）。

---

## 5. Unity 侧集成

1. 将 `Assets/Models/ppo_gather.onnx` 拖到挂载 `PPOInference` 的 GameObject 的 `modelAsset` 字段（Sentis 2.x 会自动导入为 `ModelAsset`）。
2. 其余流程（Ready → Start → 结算）由现有 `GameManager.cs` + `RLGameController.cs` 接管，无需改动。
3. 确定性推理输出 `(move, boost)` 后，`RLGameController.Step()` 会按与 Python 相同的顺序执行加速、移动、寿命、生成与碰撞结算。

---

## 6. ONNX 契约与校验

- 输入：`obs`，`float32 [batch, 45]`
- 输出：`move_logits [batch, 9]`、`boost_logits [batch, 2]`，`opset 13`
- 导出时自动执行 `onnx.checker` 与 `onnxruntime` 校验：形状、数值有限性、3 种状态（可加速 / 次数耗尽 / 加速中）下的屏蔽正确性。
