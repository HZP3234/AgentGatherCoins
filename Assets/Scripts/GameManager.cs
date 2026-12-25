using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.SceneManagement;

using Random = UnityEngine.Random;

public class GameManager : MonoBehaviour
{
  [Header("UGUI")]
  public Button startButton;
  public Button readyButton;
  public Button backButton;

  public Text timeText;
  public Text valueText;
  
  [Header("Prefabs")]
  [SerializeField] public GameObject agentPrefab;
  [SerializeField] public GameObject smallCoinPrefab;
  [SerializeField] public GameObject midCoinPrefab;
  [SerializeField] public GameObject bigCoinPrefab;
  [SerializeField] public GameObject dirtPrefab;
  
  [Header("Game Settings")]
  [SerializeField] public Transform plane;
  [SerializeField] public float totalTime = 120f;
  
  [Header("Camera")]
  [SerializeField] public CameraController cameraController;

  public float remainingTime;
  private bool isCounting = false;
  private GameObject agentInstance;
  private int totalValue = 0;

  /// <summary>是否已按下 Start 按钮（物品生成的前置条件）。</summary>
  public bool IsGameStarted { get; private set; } = false;

  /// <summary>倒计时是否已结束（结束后不再生成并清理所有物体）。</summary>
  public bool IsTimeUp { get; private set; } = false;

  void Start()
  {
      //按钮的初始化
      readyButton.enabled = true;
      startButton.enabled = false;
      backButton.enabled = true;
      
      //按钮监听事件
      startButton.onClick.AddListener(OnStartClick);
      readyButton.onClick.AddListener(OnReadyClick);
      backButton.onClick.AddListener(OnBackClick);
      
      //初始化参数
      remainingTime = totalTime;
      IsGameStarted = false;
      IsTimeUp = false;
  }

  void Update()
  {
      if (isCounting)
      {
          remainingTime -= Time.deltaTime;
          if (remainingTime <= 0)
          {
              remainingTime = 0f;
              isCounting = false;
              IsTimeUp = true;
              backButton.enabled = true;
          }
          UpdateTimeText();
      }
  }

  string FormatTime(float seconds)
  {
      int sec = Mathf.CeilToInt(seconds);
      int minutes = sec / 60;
      int remainder = sec % 60;
      return string.Format("{0:00}:{1:00}", minutes, remainder);
  }

  public void UpdateTimeText()
  {
      timeText.text = "剩余时间： " + FormatTime(remainingTime);
  }

  void UpdateValueText()
  {
      valueText.text = "总价值： " + totalValue;
  }

  void OnStartClick()
  {
      isCounting = true;
      IsGameStarted = true;   // 按下 Start 后才允许生成金币和脏物
      IsTimeUp = false;
      
      AgentController controller = FindAgentController();
      if (controller != null) controller.StartRunning();

      startButton.enabled = false;
      readyButton.enabled = false;
  }

  void OnReadyClick()
  {
      remainingTime = totalTime;
      UpdateTimeText();
      totalValue = 0;
      UpdateValueText();
      IsGameStarted = false;  // 重置为未开始状态
      IsTimeUp = false;
      
      if (agentPrefab != null)
      {
          if (agentInstance != null)
          {
              Destroy(agentInstance);
          }

          Vector3 spawnPos = Vector3.zero;
          if (plane != null)
          {
              Vector3 planeScale = plane.localScale;
              float halfX = planeScale.x * 8f * 0.5f;
              float halfZ = planeScale.z * 8f * 0.5f;

              float randX = Random.Range(-halfX, halfX);
              float randZ = Random.Range(-halfZ, halfZ);
              spawnPos = plane.position + new Vector3(randX, 2f, randZ);
          }

          agentInstance = Instantiate(agentPrefab, spawnPos, Quaternion.identity);

          // 把小球实例绑定给 AgentController（兼容脚本挂在小球 Prefab 或场景空物体上）
          AgentController controller = FindAgentController();
          if (controller != null) controller.BindAgent(agentInstance.transform);

          if (cameraController != null)
          {
              cameraController.SetTarget(agentInstance.transform);
              cameraController.StopAutoRotate();   // Ready 后先不转，等 Start
          }
      }
      
      startButton.enabled = true;
      readyButton.enabled = false;
  }

  /// <summary>优先从当前小球实例取控制器，取不到再从场景中查找（适配控制器挂在空物体上的情况）。</summary>
  AgentController FindAgentController()
  {
      if (agentInstance != null)
      {
          AgentController ac = agentInstance.GetComponent<AgentController>();
          if (ac != null) return ac;
      }
      return FindObjectOfType<AgentController>();
  }

  void OnBackClick()
  {
      SceneManager.LoadScene("IndexScene");
  }
}