import requests
import json
import sys

# 定義模型名稱 (請確保與您 ollama create 時的名稱一致)
MODEL_NAME = "Hoye-AI-Agent"
OLLAMA_URL = "http://localhost:11434/api/generate"

def test_pure_model(question):
    """
    直接發送問題給 Llama 3 微調後的模型，不夾帶任何 Context (完全關閉 RAG)
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": question,
        "stream": False,
        "options": {
            "temperature": 0.1  # 設定低隨機性，以測試事實記憶的精確度
        }
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        if response.status_code == 200:
            return response.json().get("response", "無回傳內容")
        else:
            return f"❌ 錯誤：無法連接模型 (HTTP {response.status_code})"
    except Exception as e:
        return f"❌ 異常：{str(e)}"

# 測試案例：這些問題在沒有 RAG 的情況下，一般 Llama 3 是絕對答不出來的
test_cases = [
    {
        "title": "產品組合驗證",
        "question": "請問和誼科技 (HOYE Technology) 主要提供什麼企業級 AI 解決方案？",
        "keywords": ["智匯引擎", "量子加密金庫"]
    },
    {
        "title": "權威認證驗證",
        "question": "量子加密金庫在安全性上有獲得什麼國際認證或驗證？",
        "keywords": ["NIST", "驗證"]
    }
]

if __name__ == "__main__":
    print("="*60)
    print(f"🚀 模型純權重知識驗證啟動 - 目標模型: [{MODEL_NAME}]")
    print("⚠️  本測試已完全關閉 RAG 檢索，僅測試模型內建記憶。")
    print("="*60)

    for i, case in enumerate(test_cases, 1):
        print(f"\n【測試案例 {i}】: {case['title']}")
        print(f"提問: {case['question']}")
        
        answer = test_pure_model(case['question'])
        
        print(f"\n--- 模型回答 ---")
        print(answer)
        print("-" * 30)
        
        # 自動檢查關鍵字命中
        hit_keywords = [kw for kw in case['keywords'] if kw in answer]
        if hit_keywords:
            print(f"✅ 驗證成功！命中的微調知識點: {', '.join(hit_keywords)}")
        else:
            print(f"❌ 驗證失敗：回答中未包含預期的微調關鍵字。")
        print("="*60)

    print("\n測試結束。如果上述關鍵字皆命中，代表您的微調已成功將知識內化至 .gguf 權重中。")
