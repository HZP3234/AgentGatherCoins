# 项目长期记忆

## AgentGatherCoins · PPO 训练与 Unity 推理对接
- Unity 侧已有 `RLGameController.cs`（动态场景/观测编码/步进顺序）与 `PPOInference.cs`（Sentis 加载 ONNX），Python 侧训练必须逐帧对齐。
- 对齐契约（单一数据源 `training_model/config/env_config.json`）：obs 45 维（全局 5 + 金币 4×7 + 脏物 3×4）；动作 `move_logits[9]`、`boost_logits[2]`；场 XZ∈[-32,32]、dt=0.1s、120s=1200 步；金币 150/100/50 概率 1:2:4 每 5s 生成存活 15s；脏物每 10s 生成存活 20s 扣 150；速度 10、加速 5s 速度 20 最多 2 次；拾取半径 2.5。
- 非法加速在 ONNX 图内屏蔽（`obs[1]>0 且 obs[2]<=0` 才允许 boost=1，否则 logit=-1e4），Unity 侧直接 argmax。
- ONNX 导出用 legacy TorchScript（`dynamo=False`）、opset13，输入 `obs`、输出 `move_logits`/`boost_logits`；`config/env_config.json` 中 `export.onnx_path` 现指向 `training_model/result/ppo_gather.onnx`（Unity 侧 `Assets/Models/` 目前为空，需手动拷贝）。
- Python 环境：`C:\Users\lenovo\.conda\envs\training-model\python.exe`（3.12，已装 numpy/torch-cpu/onnx/onnxruntime/onnxscript）。训练入口 `train.py`，独立导出 `export_onnx.py`。
