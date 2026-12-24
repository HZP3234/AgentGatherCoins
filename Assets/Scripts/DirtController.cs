using UnityEngine;

/// <summary>
/// 挂在脏物 Prefab 上的实例脚本，保存单个脏物的逻辑属性。
/// </summary>
public class DirtController : MonoBehaviour
{
    [Header("逻辑属性")]
    public float penalty = -150f;  // 碰到扣除的价值（负）
    public float life;             // 剩余存活时间（秒）
    public float maxLife;          // 初始寿命，供观测计算 life / 20

    [Header("视觉（不影响逻辑）")]
    public float spinSpeed = 30f;

    /// <summary>逻辑坐标：XZ 平面。</summary>
    public Vector2 XZPosition => new Vector2(transform.position.x, transform.position.z);

    public void Init(float dirtPenalty, float lifetime)
    {
        penalty = dirtPenalty;
        life = lifetime;
        maxLife = lifetime;
    }

    void Update()
    {
        // 仅视觉自转，逻辑坐标由 ItemManager 管理
        transform.Rotate(0f, spinSpeed * Time.deltaTime, 0f, Space.World);
    }
}
