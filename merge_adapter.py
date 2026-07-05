import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. 指定路徑
base_model_id = "meta-llama/Meta-Llama-3-8B-Instruct"  # 您當初訓練時用的 Base Model
adapter_path = "./hoye_llama3_adapter"
output_path = "./hoye_llama3_merged"

print("正在載入基礎模型與分詞器...")
# 在 ATOM 上可以直接用 bfloat16 載入以節省記憶體
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="cpu" 
)

print("正在將 LoRA 適配器合併至基礎模型...")
model = PeftModel.from_pretrained(base_model, adapter_path)
merged_model = model.merge_and_unload()

print(f"正在儲存完整模型至 {output_path} ...")
merged_model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print("✅ 合併完成！")
