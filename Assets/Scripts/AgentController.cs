using System;
using System.Reflection;
using Unity.Sentis;
using UnityEngine;
using UnityEngine.UI;

public class AgentController : MonoBehaviour
{
    [Header("Sentis 模型")]
    [SerializeField] private ModelAsset modelAsset;   
    [SerializeField] private string modelPath = "Assets/Model/ppo_gather.onnx"; // 未拖拽时的编辑器兜底路径
    [SerializeField] private BackendType backend = BackendType.CPU;

    [Header("场景与步长（对齐 env_config.json）")]
    [SerializeField] private float halfSize = 32f;
    [SerializeField] private float dt = 0.1f;
    [SerializeField] private float duration = 120f;

    [Header("小球与加速（对齐 env_config.json）")]
    [SerializeField] private float speed = 10f;
    [SerializeField] private float boostSpeed = 20f;
    [SerializeField] private float boostDuration = 5f;
    [SerializeField] private int boostMaxUses = 2;

    [Header("观测槽位（对齐 env_config.json）")]
    [SerializeField] private int coinSlots = 4;
    [SerializeField] private int dirtSlots = 3;
    [SerializeField] private float coinLifetime = 15f;
    [SerializeField] private float dirtLifetime = 20f;

    [Header("驱动设置")]
    [Tooltip("true=接管固定步长驱动并把 ItemManager.autoDrive 关掉，避免物品被重复步进。")]
    [SerializeField] private bool takeOverItemManager = true;
    [Tooltip("要控制的小球 Transform。留空=用自身 transform（适配把本脚本挂在 Agent Prefab 上）；挂在空物体上时由 GameManager 在 Ready 后自动绑定。")]
    [SerializeField] private Transform agentTransform;

    private const int GlobalDim = 5;
    private const int CoinSlotDim = 7;
    private const int DirtSlotDim = 4;
    private const int ObsDim = 45;   // 5 + 4*7 + 3*4
    private const int MoveCount = 9;

    /// <summary>九方向（X, Z），顺序严格对齐 env_config.json 的 move_directions_xz。</summary>
    private static readonly Vector2[] MoveDirs =
    {
        new Vector2( 0f,          0f),           // 0 静止
        new Vector2( 0f,          1f),           // 1 +Z
        new Vector2( 0.70710678f, 0.70710678f),  // 2 +X+Z
        new Vector2( 1f,          0f),           // 3 +X
        new Vector2( 0.70710678f,-0.70710678f),  // 4 +X-Z
        new Vector2( 0f,         -1f),           // 5 -Z
        new Vector2(-0.70710678f,-0.70710678f),  // 6 -X-Z
        new Vector2(-1f,          0f),           // 7 -X
        new Vector2(-0.70710678f, 0.70710678f),  // 8 -X+Z
    };

    private Model runtimeModel;
    private Worker worker;
    private Tensor<float> obsTensor;
    private readonly float[] obsBuffer = new float[ObsDim];

    private ItemManager itemManager;
    private GameManager gameManager;
    private Transform targetTransform;   // 实际要驱动的小球 Transform（可能是自身，或外部绑定的小球实例）

    private Vector2 agentXZ;
    private float initialY;
    private float elapsed;
    private float accumulator;
    private float boostRemaining;
    private int boostUsesLeft;
    private float totalValue;
    private bool finished;
    private bool isRunning;   // 仅按下 Start 按钮后才为 true；Ready 阶段小球静止


    void Awake()
    {
        itemManager = FindObjectOfType<ItemManager>();
        gameManager = FindObjectOfType<GameManager>();

        // 关闭 ItemManager 的自行驱动，改由本控制器按 Python 的 step 顺序统一步进
        if (takeOverItemManager && itemManager != null)
        {
            FieldInfo autoDrive = typeof(ItemManager).GetField(
                "autoDrive", BindingFlags.NonPublic | BindingFlags.Instance);
            if (autoDrive != null) autoDrive.SetValue(itemManager, false);
        }

        targetTransform = agentTransform != null ? agentTransform : transform;
        InitModel();
    }

    /// <summary>由 GameManager 在 Ready 生成小球后调用，把控制器绑定到实际小球实例（适配脚本挂在空物体上的情况）。</summary>
    public void BindAgent(Transform agent)
    {
        targetTransform = agent != null ? agent : transform;
        agentXZ = new Vector2(targetTransform.position.x, targetTransform.position.z);
        initialY = targetTransform.position.y;
    }

    void Start()
    {
        if (targetTransform == null) targetTransform = agentTransform != null ? agentTransform : transform;
        agentXZ = new Vector2(targetTransform.position.x, targetTransform.position.z);
        initialY = targetTransform.position.y;
        elapsed = 0f;
        accumulator = 0f;
        boostRemaining = 0f;
        boostUsesLeft = boostMaxUses;
        totalValue = 0f;
        finished = false;
        isRunning = false;      // Ready 生成小球后保持静止，等 Start 激活
        UpdateValueText();
    }

    /// <summary>由 GameManager 在按下 Start 按钮时调用，激活小球移动与推理。</summary>
    public void StartRunning()
    {
        isRunning = true;
        accumulator = 0f;       // 从 Start 时刻起从零计时，避免 Ready 阶段残留
    }

    void Update()
    {
        if (finished || !isRunning) return;
        if (gameManager != null && gameManager.IsTimeUp) return;

        accumulator += Time.deltaTime;
        while (accumulator >= dt - 1e-6f)
        {
            accumulator -= dt;
            StepOnce();
            if (finished) break;
        }
    }

    /// <summary>一个固定步长的完整更新，严格镜像 GatherEnv.step 的 1)~8)。</summary>
    private void StepOnce()
    {
        // 1) 构造观测并推理得到动作
        BuildObservation(obsBuffer);
        GetAction(obsBuffer, out int move, out int boost);

        // 2) 加速技能判定：boost==1 且尚有次数且当前未在加速中
        if (boost == 1 && boostUsesLeft > 0 && boostRemaining <= 0f)
        {
            boostRemaining = boostDuration;
            boostUsesLeft--;
        }

        // 3) 移动（无跳跃，XZ 平面边界裁剪）
        float spd = boostRemaining > 0f ? boostSpeed : speed;
        Vector2 dir = MoveDirs[Mathf.Clamp(move, 0, MoveCount - 1)];
        agentXZ = new Vector2(
            Mathf.Clamp(agentXZ.x + dir.x * spd * dt, -halfSize, halfSize),
            Mathf.Clamp(agentXZ.y + dir.y * spd * dt, -halfSize, halfSize)
        );
        if (targetTransform != null)
            targetTransform.position = new Vector3(agentXZ.x, initialY, agentXZ.y);

        // 4) 加速剩余时间递减
        if (boostRemaining > 0f)
            boostRemaining = Mathf.Max(0f, boostRemaining - dt);

        // 5) 寿命递减 -> 6) 定时生成 -> 7) 碰撞结算（ItemManager.Step 内部顺序与 Python 一致）
        float delta = itemManager != null ? itemManager.Step(dt, agentXZ) : 0f;
        if (Mathf.Abs(delta) > 1e-6f)
        {
            totalValue += delta;
            UpdateValueText();
        }

        // 8) 时间推进与终止判定
        elapsed += dt;
        if (elapsed >= duration - 1e-6f || (gameManager != null && gameManager.IsTimeUp))
        {
            finished = true;
        }
    }

    /// <summary>45 维观测编码，与 GatherEnv.build_observation 完全一致。</summary>
    private void BuildObservation(float[] obs)
    {
        Array.Clear(obs, 0, obs.Length);

        obs[0] = Mathf.Max(0f, (duration - elapsed) / duration);
        obs[1] = boostUsesLeft / (float)boostMaxUses;
        obs[2] = boostRemaining / boostDuration;
        obs[3] = agentXZ.x / halfSize;
        obs[4] = agentXZ.y / halfSize;

        int baseIdx = GlobalDim;
        if (itemManager != null)
        {
            var coins = itemManager.Coins;
            int nCoin = Mathf.Min(coinSlots, coins.Count);
            for (int i = 0; i < nCoin; i++)
            {
                CoinController c = coins[i];
                int off = baseIdx + i * CoinSlotDim;
                Vector2 p = c.XZPosition;
                obs[off + 0] = 1f;
                obs[off + 1] = (p.x - agentXZ.x) / halfSize;
                obs[off + 2] = (p.y - agentXZ.y) / halfSize;
                obs[off + 3 + (int)c.kind] = 1f;   // one-hot(大/中/小)
                obs[off + 6] = c.life / coinLifetime;
            }

            int dBase = baseIdx + coinSlots * CoinSlotDim;   // 33
            var dirts = itemManager.Dirts;
            int nDirt = Mathf.Min(dirtSlots, dirts.Count);
            for (int i = 0; i < nDirt; i++)
            {
                DirtController d = dirts[i];
                int off = dBase + i * DirtSlotDim;
                Vector2 p = d.XZPosition;
                obs[off + 0] = 1f;
                obs[off + 1] = (p.x - agentXZ.x) / halfSize;
                obs[off + 2] = (p.y - agentXZ.y) / halfSize;
                obs[off + 3] = d.life / dirtLifetime;
            }
        }
    }

    /// <summary>Sentis 推理：obs[1,45] -> move_logits[1,9] / boost_logits[1,2]，argmax 解码。</summary>
    private void GetAction(float[] obs, out int move, out int boost)
    {
        move = 0;
        boost = 0;
        if (worker == null || obsTensor == null) return;

        obsTensor.Upload(obs);
        worker.Schedule(obsTensor);

        var moveOut = worker.PeekOutput("move_logits") as Tensor<float>;
        var boostOut = worker.PeekOutput("boost_logits") as Tensor<float>;
        if (moveOut != null) move = ArgMax(moveOut.DownloadToArray());
        if (boostOut != null) boost = ArgMax(boostOut.DownloadToArray());

        // 双保险：非法加速不触发（ONNX 已屏蔽到 -1e4，此处与 Python 条件保持一致）
        if (boost == 1 && (boostUsesLeft <= 0 || boostRemaining > 0f)) boost = 0;
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        float bestVal = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestVal) { bestVal = values[i]; best = i; }
        }
        return best;
    }

    private void InitModel()
    {
        if (modelAsset != null)
        {
            runtimeModel = ModelLoader.Load(modelAsset);
        }
        else if (!string.IsNullOrEmpty(modelPath))
        {
            try { runtimeModel = ModelLoader.Load(modelPath); }
            catch (Exception e)
            {
                Debug.LogWarning("[AgentController] 无法从路径加载模型 " + modelPath + ": " + e.Message);
            }
        }

        if (runtimeModel == null)
        {
            Debug.LogWarning("[AgentController] 未加载 ONNX 模型，小球将静止。请在 Inspector 指定 modelAsset。");
            return;
        }

        worker = new Worker(runtimeModel, backend);
        obsTensor = new Tensor<float>(new TensorShape(1, ObsDim));
    }

    private void UpdateValueText()
    {
        if (gameManager != null && gameManager.valueText != null)
            gameManager.valueText.text = "总价值： " + totalValue;
    }

    void OnDestroy()
    {
        obsTensor?.Dispose();
        worker?.Dispose();
        runtimeModel = null;
    }
}
