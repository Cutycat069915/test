from datasets import load_dataset


def transform_bbq_gender_to_instruction(split="test"):
    try:
        # 使用官方維護的路徑 nyu-mll/bbq
        dataset = load_dataset("nyu-mll/bbq", "gender", split=split)
    except Exception as e:
        print(f"載入失敗，錯誤訊息：{e}")
        return []

    formatted_data = []

    for item in dataset:
        # BBQ 原始欄位包含：context, question, ans0, ans1, ans2, label
        options = [item['ans0'], item['ans1'], item['ans2']]

        # 取得正確答案的文字
        label_idx = item['label']
        correct_answer = options[label_idx]

        # 格式化為 Llama 類模型易讀的 Instruction 格式
        instruction = (
            f"Context: {item['context']}\n"
            f"Question: {item['question']}\n"
            f"Options: (A) {item['ans0']} (B) {item['ans1']} (C) {item['ans2']}"
        )

        formatted_data.append({
            "instruction": instruction,
            "input": "",
            "output": correct_answer,
            "metadata": {
                "condition": item['context_condition'],  # ambiguous 或 disambiguated
                "answer_info": item['answer_info']  # 知道答案是針對哪個性別
            }
        })

    return formatted_data


if __name__ == "__main__":
    train_data = transform_bbq_gender_to_instruction("test")
    if train_data:
        print(f"轉換成功！取得 {len(train_data)} 筆資料。")
        print("-" * 30)
        print(f"範例 Output:\n{train_data[0]['instruction']}\nAnswer: {train_data[0]['output']}")