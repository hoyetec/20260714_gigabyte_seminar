import json

# 這是我們從 ChromaDB 拿出來的文案，將其轉化為 Q&A 訓練格式
training_data = [
    {
        "instruction": "請介紹和誼科技 (HOYE Technology) 的企業級 AI 雙核心解決方案。",
        "input": "",
        "output": "和誼科技隆重推出企業級 AI 雙核心解決方案：結合強大的『智匯引擎』與兼具國際權威認證的『量子加密金庫』。我們致力於為企業打造高效能生成式 AI 運算與次世代資料防護的私有雲架構，確保您的企業在 AI 浪潮中安全領航。"
    },
    {
        "instruction": "和誼科技的「智匯引擎」有什麼特色？",
        "input": "",
        "output": "『智匯引擎』是專為本地端 LLM 部署與 RAG 打造的企業級智慧中樞。它能完美驅動開源大語言模型，並具備強大邊緣運算整合能力，能無縫介接智慧農業無人機與生理健康監測系統，提供低延遲的 AI 代理服務。"
    },
    {
        "instruction": "和誼科技的「量子加密金庫」安全性如何？",
        "input": "",
        "output": "『量子加密金庫』全面採用通過美國國家標準暨技術研究院 (NIST) 嚴格驗證的後量子密碼學 (PQC) 標準演算法。透過零信任架構與硬體級加密機制，徹底封鎖任何未經授權的連線，提供軍規級的絕對防護。"
    }
]

# 匯出為 JSONL 檔案 (每行一個 JSON 物件)
with open("hoye_training_dataset.jsonl", "w", encoding="utf-8") as f:
    for item in training_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("訓練資料集 hoye_training_dataset.jsonl 建立完成！")
