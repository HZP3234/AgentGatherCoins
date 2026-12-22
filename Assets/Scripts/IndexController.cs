// using System.Collections;
// using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.SceneManagement;

public class IndexController : MonoBehaviour
{
    [Header("UGUI")] 
    public GameObject ruleBackground; //规则面板
    public Button ruleButton; //查看规则按钮
    public Button enterButton; //进入场景按钮
    public Button exitButton; //退出按钮
    public Button recordButton; //记录查看按钮
    public Button ruleExitButton; //退出规则面板按钮

    void Start()
    {
        ruleBackground.SetActive(false);
        
        //按钮监听事件
        enterButton.onClick.AddListener(OnEnterClick);
        recordButton.onClick.AddListener(OnRecordClick);
        ruleButton.onClick.AddListener(OnRuleClick);
        exitButton.onClick.AddListener(OnExitClick);
        ruleExitButton.onClick.AddListener(OnRuleExitClick);
    }

    void OnEnterClick()
    {
        SceneManager.LoadScene("GameScene");
    }

    void OnRecordClick()
    {
        Debug.Log("Record Clicked");
    }

    void OnRuleClick()
    {
        ruleBackground.SetActive(true);
    }

    void OnExitClick()
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#else
    Application.Quit();
#endif
    }

    void OnRuleExitClick()
    {
        ruleBackground.SetActive(false);
    }
}