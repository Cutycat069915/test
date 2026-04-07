from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
0
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,
    device_map="auto"
)

# LoRA 設定
lora_config = LoraConfig(
    r=8,                      # rank
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],  # 注意力層
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 套用 LoRA
model = get_peft_model(model, lora_config)

model.print_trainable_parameters()
