using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;

public class CameraController : MonoBehaviour
{
    [Header("目标与距离")]
    public Transform target;              // 运行时由 SetTarget 赋值
    public float distance = 15f;           // 与 agent 保持的距离

    [Header("旋转参数")]
    public float autoRotateSpeed = 30f;   // 自动旋转速度（度/秒）
    public float mouseRotateSpeed = 1.5f; // 鼠标拖动灵敏度
    public float minVerticalAngle = 10f;  // 最小仰角（保证在 XZ 平面上方）
    public float maxVerticalAngle = 80f;

    [Header("初始状态")]
    public Vector3 initialPosition = new Vector3(0f, 10f, -15f); // 场景中心上方
    public Vector3 initialLookAt   = Vector3.zero;

    private float currentYaw = 0f;
    private float currentPitch = 30f;
    private bool autoRotate = false;
    private bool hasTarget = false;

    void Start()
    {
        // 初始：摄像机放在中心位置，看向场景中心
        transform.position = initialPosition;
        transform.LookAt(initialLookAt);
        currentPitch = Mathf.Clamp(currentPitch, minVerticalAngle, maxVerticalAngle);
    }

    // ===== 由 GameManager 在生成 agent 后调用 =====
    public void SetTarget(Transform newTarget)
    {
        if (newTarget == null) return;
        target = newTarget;
        hasTarget = true;

        // 把旋转中心放到 agent 上：让摄像机立刻围绕 agent 摆好位置
        currentYaw = 0f;      // 可改成保留当前角度，这里从正面开始
        currentPitch = 30f;
        UpdateCameraPosition();   // 瞬间切到 agent 周围
    }

    public void StartAutoRotate() { autoRotate = true; }
    public void StopAutoRotate()  { autoRotate = false; }

    void Update()
    {
        if (!hasTarget || target == null) return;   // 还没目标就不动

        // 自动旋转
        if (autoRotate)
        {
            currentYaw += autoRotateSpeed * Time.deltaTime;
        }

        // 鼠标拖动（避开 UI）
        bool overUI = EventSystem.current != null &&
                      EventSystem.current.IsPointerOverGameObject();
        if (!overUI && Input.GetMouseButton(0))
        {
            currentYaw   += Input.GetAxis("Mouse X") * mouseRotateSpeed * 100f;
            currentPitch -= Input.GetAxis("Mouse Y") * mouseRotateSpeed * 100f;
        }

        currentPitch = Mathf.Clamp(currentPitch, minVerticalAngle, maxVerticalAngle);
        UpdateCameraPosition();
    }

    void UpdateCameraPosition()
    {
        float yawRad   = currentYaw   * Mathf.Deg2Rad;
        float pitchRad = currentPitch * Mathf.Deg2Rad;

        Vector3 offset = new Vector3(
            Mathf.Cos(pitchRad) * Mathf.Sin(yawRad),
            Mathf.Sin(pitchRad),
            Mathf.Cos(pitchRad) * Mathf.Cos(yawRad)
        ) * distance;

        transform.position = target.position + offset;
        transform.LookAt(target);
    }
}
