using System.Collections.Generic;
using UnityEngine;

public class ItemManager : MonoBehaviour
{
    [Header("Prefabs（留空则自动从 GameManager 读取）")]
    [SerializeField] private GameObject bigCoinPrefab;
    [SerializeField] private GameObject midCoinPrefab;
    [SerializeField] private GameObject smallCoinPrefab;
    [SerializeField] private GameObject dirtPrefab;

    [Header("场地 / 步长（对齐 env_config.json）")]
    [SerializeField] private float halfSize = 32f;
    [SerializeField] private float dt = 0.1f;
    [SerializeField] private float pickupRadius = 2.5f;

    [Header("金币规则")]
    [SerializeField] private float coinSpawnInterval = 5f;
    [SerializeField] private float coinLifetime = 15f;
    [SerializeField] private float[] coinValues = { 150f, 100f, 50f };
    [SerializeField] private int[] coinProbRatio = { 1, 2, 4 };

    [Header("脏物规则")]
    [SerializeField] private float dirtSpawnInterval = 10f;
    [SerializeField] private float dirtLifetime = 20f;
    [SerializeField] private float dirtPenalty = -150f;

    [Header("调试驱动")]
    [Tooltip("true=本脚本按固定步长自行步进（便于当前阶段单独验证）；接入 RLGameController 后设为 false。")]
    [SerializeField] private bool autoDrive = true;
    [Tooltip("autoDrive 下的小球位置来源；留空则只做生成/寿命，不结算碰撞。")]
    [SerializeField] private Transform agentTransform;

    private readonly List<CoinController> coins = new List<CoinController>();
    private readonly List<DirtController> dirts = new List<DirtController>();
    private float coinTimer;
    private float dirtTimer;
    private float accumulator;

    private GameManager gameManager;

    /// <summary>是否已执行过倒计时结束清理（避免每帧重复清理）。</summary>
    private bool timeUpHandled = false;

    public IReadOnlyList<CoinController> Coins => coins;
    public IReadOnlyList<DirtController> Dirts => dirts;

    void Awake()
    {
        BindPrefabsFromGameManager();
        gameManager = FindObjectOfType<GameManager>();
    }

    void Start()
    {
        ResetItems();
    }

    void Update()
    {
        if (!autoDrive) return;

        // 倒计时结束后停止驱动，并清理一次
        if (gameManager != null && gameManager.IsTimeUp)
        {
            if (!timeUpHandled)
            {
                timeUpHandled = true;
                ClearAllItems();   // 删除所有金币和脏物（不涉及 agent）
            }
            return;
        }
        else
        {
            timeUpHandled = false;   // 新一局或未结束时重置标记
        }

        accumulator += Time.deltaTime;
        while (accumulator >= dt - 1e-6f)
        {
            accumulator -= dt;
            Vector2 agentXZ = agentTransform != null
                ? new Vector2(agentTransform.position.x, agentTransform.position.z)
                : Vector2.zero;
            Step(dt, agentXZ);
        }
    }

    private void BindPrefabsFromGameManager()
    {
        GameManager gm = FindObjectOfType<GameManager>();
        if (gm == null) return;
        if (bigCoinPrefab == null) bigCoinPrefab = gm.bigCoinPrefab;
        if (midCoinPrefab == null) midCoinPrefab = gm.midCoinPrefab;
        if (smallCoinPrefab == null) smallCoinPrefab = gm.smallCoinPrefab;
        if (dirtPrefab == null) dirtPrefab = gm.dirtPrefab;
    }

    /// <summary>重开一局：清空全部物体与生成计时器（对应 GatherEnv.reset）。</summary>
    public void ResetItems()
    {
        ClearAllItems();
        accumulator = 0f;
        timeUpHandled = false;
    }

    /// <summary>删除所有金币和脏物（不包括 agent）。</summary>
    public void ClearAllItems()
    {
        for (int i = coins.Count - 1; i >= 0; i--)
        {
            if (coins[i] != null) Destroy(coins[i].gameObject);
        }
        for (int i = dirts.Count - 1; i >= 0; i--)
        {
            if (dirts[i] != null) Destroy(dirts[i].gameObject);
        }
        coins.Clear();
        dirts.Clear();
        coinTimer = 0f;
        dirtTimer = 0f;
    }

    /// <summary>
    /// 一个固定步长的完整物体更新：寿命 → 生成 → 碰撞结算。
    /// 返回本步价值变化（拾取金币为正、碰到脏物为负）。
    /// </summary>
    public float Step(float stepDt, Vector2 agentXZ)
    {
        TickLifetime(stepDt);
        TickSpawn(stepDt);
        return ResolvePickups(agentXZ, pickupRadius);
    }

    /// <summary>5) 寿命递减并移除过期物体（先金币后脏物）。</summary>
    public void TickLifetime(float stepDt)
    {
        for (int i = coins.Count - 1; i >= 0; i--)
        {
            coins[i].life -= stepDt;
            if (coins[i].life <= 1e-6f)
            {
                Destroy(coins[i].gameObject);
                coins.RemoveAt(i);
            }
        }
        for (int i = dirts.Count - 1; i >= 0; i--)
        {
            dirts[i].life -= stepDt;
            if (dirts[i].life <= 1e-6f)
            {
                Destroy(dirts[i].gameObject);
                dirts.RemoveAt(i);
            }
        }
    }

    /// <summary>6) 定时动态生成（先金币后脏物）。仅当 Start 后且倒计时未结束时生成。</summary>
    public void TickSpawn(float stepDt)
    {
        // 未按下 Start 或倒计时已结束，不生成任何物体，也不推进生成计时器
        if (gameManager != null && (!gameManager.IsGameStarted || gameManager.IsTimeUp))
            return;

        coinTimer += stepDt;
        while (coinTimer >= coinSpawnInterval - 1e-6f)
        {
            coinTimer -= coinSpawnInterval;
            SpawnCoin();
        }

        dirtTimer += stepDt;
        while (dirtTimer >= dirtSpawnInterval - 1e-6f)
        {
            dirtTimer -= dirtSpawnInterval;
            SpawnDirt();
        }
    }

    /// <summary>按 1:2:4 概率生成一个金币（0=大150、1=中100、2=小50）。</summary>
    private void SpawnCoin()
    {
        int total = 0;
        for (int k = 0; k < coinProbRatio.Length; k++) total += coinProbRatio[k];

        float r = Random.value * total;
        int kind = coinProbRatio.Length - 1;
        float acc = 0f;
        for (int k = 0; k < coinProbRatio.Length; k++)
        {
            acc += coinProbRatio[k];
            if (r < acc) { kind = k; break; }
        }

        GameObject prefab = kind == 0 ? bigCoinPrefab : kind == 1 ? midCoinPrefab : smallCoinPrefab;
        if (prefab == null) return;

        GameObject go = Instantiate(prefab, RandomXZPosition(prefab), prefab.transform.rotation);
        CoinController coin = go.GetComponent<CoinController>();
        if (coin == null) coin = go.AddComponent<CoinController>();
        coin.Init((CoinKind)kind, coinValues[kind], coinLifetime);
        coins.Add(coin);
    }

    /// <summary>生成一个脏物。</summary>
    private void SpawnDirt()
    {
        if (dirtPrefab == null) return;

        GameObject go = Instantiate(dirtPrefab, RandomXZPosition(dirtPrefab), dirtPrefab.transform.rotation);
        DirtController dirt = go.GetComponent<DirtController>();
        if (dirt == null) dirt = go.AddComponent<DirtController>();
        dirt.Init(dirtPenalty, dirtLifetime);
        dirts.Add(dirt);
    }

    /// <summary>在场地内随机取 XZ 位置，Y 保留 Prefab 自身高度。</summary>
    private Vector3 RandomXZPosition(GameObject prefab)
    {
        return new Vector3(
            Random.Range(-halfSize, halfSize),
            prefab.transform.position.y,
            Random.Range(-halfSize, halfSize)
        );
    }

    /// <summary>
    /// 7) 碰撞结算，镜像 Python 侧：
    /// </summary>
    public float ResolvePickups(Vector2 agentXZ, float radius)
    {
        bool gotCoin = ResolveCoins(agentXZ, radius, out float coinDelta);
        float delta = coinDelta;
        if (gotCoin)  // 只有吃到金币时才结算脏物，与训练环境严格一致
        {
            ResolveDirts(agentXZ, radius, out float dirtDelta);
            delta += dirtDelta;
        }
        return delta;
    }

    private bool ResolveCoins(Vector2 agentXZ, float radius, out float delta)
    {
        float r2 = radius * radius;
        delta = 0f;
        bool changed = false;
        for (int i = coins.Count - 1; i >= 0; i--)
        {
            Vector2 d = coins[i].XZPosition - agentXZ;
            if (d.sqrMagnitude <= r2)
            {
                delta += coins[i].value;
                Destroy(coins[i].gameObject);
                coins.RemoveAt(i);
                changed = true;
            }
        }
        return changed;
    }

    private bool ResolveDirts(Vector2 agentXZ, float radius, out float delta)
    {
        float r2 = radius * radius;
        delta = 0f;
        bool changed = false;
        for (int i = dirts.Count - 1; i >= 0; i--)
        {
            Vector2 d = dirts[i].XZPosition - agentXZ;
            if (d.sqrMagnitude <= r2)
            {
                delta += dirts[i].penalty;
                Destroy(dirts[i].gameObject);
                dirts.RemoveAt(i);
                changed = true;
            }
        }
        return changed;
    }
}