import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer

# 1. 指定基礎模型 (建議使用 Llama-3-8B 或 Qwen2-7B)
# 注意：如果是 Llama-3，請確保已在 Hugging Face 獲得授權並登入
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
dataset_path = "Gender_identity.jsonl"

# 2. 載入分詞器 (Tokenizer)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token # 設定 Pad Token
tokenizer.padding_side = "right"

# 3. 4-bit 量化設定 (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

# 4. 載入基礎模型
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto" # 自動分配到顯卡
)

# 為量化訓練做準備
model = prepare_model_for_kbit_training(model)

# 5. LoRA 參數設定
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], # 針對 Transformer 的注意力層
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

# 6. 載入你產生的 Gender_identity.jsonl 資料
dataset = load_dataset("json", data_files=dataset_path, split="train")

# 7. 訓練參數設定
training_args = TrainingArguments(
    output_dir="./results_bbq_gender",
    num_train_epochs=3,             # 訓練 3 輪
    per_device_train_batch_size=4,  # 如果顯存不足(OOM)，請改為 1 或 2
    gradient_accumulation_steps=4,  # 累積 4 次更新一次權重，等同於 batch size 16
    learning_rate=2e-4,
    fp16=False,                     # 如果是 30/40 系列顯卡，改 bf16=True
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none"                # 不上傳日誌到 wandb
)

# 8. 使用 SFTTrainer 開始訓練
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    dataset_text_field="prompt",    # 這裡要對應你 jsonl 裡的 key
    max_seq_length=512,
    tokenizer=tokenizer,
    args=training_args,
)

print("--- 開始訓練 ---")
trainer.train()

# 9. 儲存訓練好的 Adapter (這只是增量權重，不是整個模型)
trainer.save_model("./bbq_gender_lora_adapter")
print("--- 訓練完成，Adapter 已儲存至 bbq_gender_lora_adapter ---")