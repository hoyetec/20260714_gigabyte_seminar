import torch
from datasets import load_dataset
# from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# from trl import SFTTrainer
from trl import SFTTrainer, SFTConfig

# 1. 配置與模型載入
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# 2. 準備訓練資料
dataset = load_dataset("json", data_files="hoye_training_dataset.jsonl", split="train")

# 3. LoRA 設定
lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")

# 4. 訓練參數
# train_args = TrainingArguments(
train_args = SFTConfig(
    output_dir="./hoye_llama3_adapter",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    max_steps=100,
    bf16=False,
    fp16=True,
    logging_steps=1,
    dataset_text_field="output"  # <--- 將指定資料欄位的參數移到這裡
)

# 5. 執行訓練
trainer = SFTTrainer(
    model=AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config),
    train_dataset=dataset,
    peft_config=lora_config,
    args=train_args,
    # dataset_text_field="output" # 根據您的 JSON 欄位調整
)
trainer.train()
trainer.model.save_pretrained("./hoye_llama3_adapter")
