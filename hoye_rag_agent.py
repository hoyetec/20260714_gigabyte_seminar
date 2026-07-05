import chromadb
from chromadb.utils import embedding_functions
import requests

def initialize_rag_system():
    """初始化並連接 ChromaDB 與 Ollama Embedding 模型"""
    try:
        # 連接本地端 ChromaDB
        chroma_client = chromadb.HttpClient(host='localhost', port=8000)
        
        # 設定 Ollama 向量模型 (必須與寫入時使用的模型一致)
        ollama_ef = embedding_functions.OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name="nomic-embed-text"
        )
        
        # 取得上一階段建立的「和誼科技」產品知識庫
        collection = chroma_client.get_collection(
            name="hoye_products_promo_v2", 
            embedding_function=ollama_ef
        )
        return collection
    except Exception as e:
        print(f"系統初始化失敗，請確認 ChromaDB 與 Ollama 是否已啟動。錯誤訊息: {e}")
        return None

def ask_hoye_ai(collection, question):
    """執行 RAG 檢索，並呼叫 Llama 3 生成回答"""
    # 1. 查詢 ChromaDB，取得最相關的 1 筆參考文案
    results = collection.query(
        query_texts=[question],
        n_results=1
    )
    
    # 2. 擷取檢索到的 Context
    if results['documents'] and len(results['documents'][0]) > 0:
        retrieved_context = results['documents'][0][0]
    else:
        retrieved_context = "目前資料庫中沒有相關資訊。"

    # 3. 動態組裝防幻覺的 System Prompt
    system_prompt = (
        "你是一位專業的和誼科技 (HOYE Technology) 技術顧問與業務代表。\n"
        "請你『嚴格根據以下提供的參考資料』來回答使用者的問題，並展現出自信與專業的語氣。請使用繁體中文回答。\n"
        "如果參考資料中沒有提及相關資訊，請誠實回答「目前沒有相關資訊」，絕對不可以自行編造。\n\n"
        f"【參考資料】:\n{retrieved_context}\n"
    )
    
    # 4. 準備送給 Ollama (Llama 3) 的 JSON 負載
    ollama_payload = {
        "model": "llama3",
        "prompt": f"{system_prompt}\n\n【客戶提問】:\n{question}\n\n【專業回答】:",
        "stream": False # 設定為 False 以便一次性接收完整回答
    }
    
    # 5. 呼叫 Llama 3
    try:
        response = requests.post("http://localhost:11434/api/generate", json=ollama_payload)
        if response.status_code == 200:
            return response.json().get("response", "Llama 3 未回傳有效內容。")
        else:
            return f"呼叫 Llama 3 失敗，狀態碼: {response.status_code}"
    except requests.exceptions.RequestException as e:
        return f"連線至 Ollama 失敗: {e}"

# ==========================================
# 主程式執行區塊
# ==========================================
if __name__ == "__main__":
    print("啟動系統中...")
    hoye_collection = initialize_rag_system()
    
    if hoye_collection:
        print("\n" + "="*50)
        print("🤖 和誼科技 (HOYE Technology) 專屬 AI 助理已上線！")
        print("💡 測試提示：您可以詢問關於『智匯引擎』或『量子加密金庫 (NIST認證)』的問題。")
        print("輸入 'exit' 即可離開系統。")
        print("="*50)
        
        # 建立互動式對話迴圈
        while True:
            user_question = input("\n請輸入您的問題：")
            
            if user_question.lower() in ['exit', 'quit']:
                print("系統已關閉，祝您開發順利！")
                break
                
            if not user_question.strip():
                continue
            
            print("\n🔍 [系統] 正在搜尋 ChromaDB 並生成回答中...")
            answer = ask_hoye_ai(hoye_collection, user_question)
            
            print(f"\n【Llama 3 回答】:\n{answer}\n")
            print("-" * 50)
