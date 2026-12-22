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
  public Button recordButton;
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

  private float remainingTime;
  private bool isCounting=false;
  private GameObject agentInstance;
  private int totalValue = 0;

  void Start()
  {
      //按钮的初始化
      readyButton.enabled = true;
      startButton.enabled = false;
      recordButton.enabled = false;
      backButton.enabled = true;
      
      //按钮监听事件
      startButton.onClick.AddListener(OnStartClick);
      readyButton.onClick.AddListener(OnReadyClick);
      recordButton.onClick.AddListener(OnRecordClick);
      backButton.onClick.AddListener(OnBackClick);
      
      //初始化参数
      remainingTime = totalTime;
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
              recordButton.enabled = true;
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

  void UpdateTimeText()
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
      startButton.enabled = false;
      readyButton.enabled = false;
      recordButton.enabled = false;
  }

  void OnReadyClick()
  {
      remainingTime = totalTime;
      UpdateTimeText();
      totalValue = 0;
      UpdateValueText();
      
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
      }
      
      startButton.enabled = true;
      readyButton.enabled = false;
  }

  void OnRecordClick()
  {
      Debug.Log("Recording...");
  }

  void OnBackClick()
  {
      SceneManager.LoadScene("IndexScene");
  }
}
