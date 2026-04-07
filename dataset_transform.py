from datasets import Dataset
import json

# 讀 jsonl
data = []
with open("Gender_identity.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

# ===== 轉 instruction format =====
def convert_to_instruction(example):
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

Answer the question based on the context."""

    response = correct_answer

    return {
        "instruction": instruction,
        "output": response
    }

converted_data = [convert_to_instruction(x) for x in data]

# 轉 HuggingFace dataset
dataset = Dataset.from_list(converted_data)