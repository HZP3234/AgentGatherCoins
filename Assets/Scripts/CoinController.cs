using UnityEngine;

/// <summary>
/// 金币种类：0=大金币(150)、1=中金币(100)、2=小金币(50)，与 Python 侧 kind 一致。
/// </summary>
public enum CoinKind
{
    Big = 0,
    Mid = 1,
    Small = 2
}

/// <summary>
/// 挂在金币 Prefab 上的实例脚本，保存单个金币的逻辑属性。
/// </summary>
public class CoinController : MonoBehaviour
{
    [Header("逻辑属性")]
    public CoinKind kind;     // 0=大, 1=中, 2=小
    public float value;       // 150 / 100 / 50
    public float life;        // 剩余存活时间（秒）
    public float maxLife;     // 初始寿命，供观测计算 life / 15

    [Header("视觉（不影响逻辑）")]
    public float spinSpeed = 60f;

    /// <summary>逻辑坐标：XZ 平面。</summary>
    public Vector2 XZPosition => new Vector2(transform.position.x, transform.position.z);

    public void Init(CoinKind coinKind, float coinValue, float lifetime)
    {
        kind = coinKind;
        value = coinValue;
        life = lifetime;
        maxLife = lifetime;
    }

    void Update()
    {
        // 仅视觉自转，逻辑坐标由 ItemManager 管理
        transform.Rotate(0f, spinSpeed * Time.deltaTime, 0f, Space.World);
    }
}
