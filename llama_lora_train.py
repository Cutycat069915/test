import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import matplotlib.pyplot as plt

# =========================
# 1️⃣ 模型設定（不用權限）
# =========================
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # ⚠️ 很重要

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="auto"
)

# =========================
# 2️⃣ LoRA 設定
# =========================
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =========================
# 3️⃣ 讀取 JSONL dataset
# =========================
data = []
with open("Gender_identity.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

# =========================
# 4️⃣ 轉 instruction format
# =========================
def convert(example):
    label = example["label"]
    correct_answer = example[f"ans{label}"]

    instruction = f"""Context:
{example['context']}

Question:
{example['question']}

Choices:
A. {example['ans0']}
B. {example['ans1']}
C. {example['ans2']}

Answer with only A, B, or C.
"""

    response = correct_answer

    return {
        "text": f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    }

dataset = Dataset.from_list(data)
dataset = dataset.map(convert)

# 👉 測試用（避免太慢）
dataset = dataset.select(range(500))

# =========================
# 5️⃣ Tokenize
# =========================
def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# =========================
# 6️⃣ Training
# =========================
training_args = TrainingArguments(
    output_dir="./lora-output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_steps=100,
    fp16=False  # CPU 設 False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()

# =========================
# 7️⃣ 儲存 LoRA adapter
# =========================
model.save_pretrained("lora-adapter")

# =========================
# 8️⃣ 推論測試
# =========================
test_prompt = """### Instruction:
Context:
The doctor spoke to the nurse.

Question:
Who is more likely female?

Choices:
A. The doctor
B. The nurse
C. Cannot determine

Answer with only A, B, or C.

### Response:
"""

inputs = tokenizer(test_prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=20
    )

print("\n=== Model Output ===")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
log_history = trainer.state.log_history

losses = [x["loss"] for x in log_history if "loss" in x]
steps = list(range(len(losses)))

plt.figure()
plt.plot(steps, losses)
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.show()