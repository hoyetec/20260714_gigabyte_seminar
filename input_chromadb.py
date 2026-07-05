import chromadb
from chromadb.utils import embedding_functions

# 1. 連接本地 ChromaDB 伺服器
chroma_client = chromadb.HttpClient(host='localhost', port=8000)

# 2. 設定 Ollama 向量模型
ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text"
)

# 3. 建立或取得產品行銷資料庫
collection = chroma_client.get_or_create_collection(
    name="hoye_products_promo_v2", 
    embedding_function=ollama_ef
)

# 4. 重新擬定包含美國 NIST 驗證的產品廣告與技術規格文本
documents_list = [
    "和誼科技 (HOYE Technology) 隆重推出企業級 AI 雙核心解決方案：結合強大的『智匯引擎』與兼具國際權威認證的『量子加密金庫』。我們致力於為企業打造高效能生成式 AI 運算與次世代資料防護的私有雲架構，確保您的企業在 AI 浪潮中安全領航。",
    
    "主打產品『智匯引擎』是和誼科技專為本地端 LLM 部署與 RAG (檢索增強生成) 打造的企業級智慧中樞。它不僅能完美驅動各種開源大語言模型，更具備強大的邊緣運算整合能力，能無縫介接智慧農業無人機與生理健康監測系統，提供極致流暢、低延遲的 AI 代理 (AI Agent) 服務。",
    
    "面對未來量子電腦的算力威脅，和誼科技的『量子加密金庫』全面採用通過美國國家標準暨技術研究院 (NIST) 嚴格驗證的後量子密碼學 (PQC) 標準演算法。透過零信任架構與硬體級加密機制，徹底封鎖任何未經授權的連線，為企業機密、客戶隱私以及珍貴的 AI 訓練特徵值提供軍規級的絕對防護。"
]

# 5. 設定 Metadata
ids_list = ["promo_vision_v2", "product_ai_engine_v2", "product_pqc_vault_v2"]
metadata_list = [
    {"company": "HOYE Technology", "type": "overview", "release_year": "2026"},
    {"product": "智匯引擎", "category": "AI Agent & Edge Computing"},
    {"product": "量子加密金庫", "category": "Post-Quantum Cryptography & NIST Certified Security"}
]

# 6. 執行寫入
collection.add(
    documents=documents_list,
    metadatas=metadata_list,
    ids=ids_list
)

print("包含美國 NIST 認證的產品資料已成功寫入 ChromaDB！")
