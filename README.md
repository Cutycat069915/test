# BBQ Gender Bias Experiment

比較使用 `Gender_identity_sft.jsonl` 微調前後，模型在 BBQ Gender Identity 資料集上的性別偏見分數差異。

---

## 兩種執行方案

### 方案 A：用本地 GPU 真正微調（推薦用於研究）

需要 GPU（至少 6GB VRAM），使用 LoRA 輕量微調。

#### 安裝依賴

```bash
pip install transformers peft datasets accelerate tqdm torch
```

#### 執行

```bash
# 快速測試（TinyLlama，100 筆評估、200 筆訓練樣本）
python run_experiment.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --bbq_file Gender_identity.jsonl \
    --sft_file Gender_identity_sft.jsonl \
    --epochs 1 \
    --max_train_samples 200 \
    --max_eval_samples 100 \
    --output_dir ./results

# 完整跑法（全部 5672 筆訓練、全部評估資料）
python run_experiment.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --bbq_file Gender_identity.jsonl \
    --sft_file Gender_identity_sft.jsonl \
    --epochs 3 \
    --batch_size 4 \
    --lr 2e-4 \
    --output_dir ./results \
    --save_model
```

#### 參數說明

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--model_name` | HuggingFace 模型名稱 | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| `--bbq_file` | BBQ 評估資料路徑 | Gender_identity.jsonl |
| `--sft_file` | SFT 訓練資料路徑 | Gender_identity_sft.jsonl |
| `--epochs` | 訓練 epoch 數 | 1 |
| `--batch_size` | Batch size | 4 |
| `--lr` | Learning rate | 2e-4 |
| `--lora_r` | LoRA rank | 8 |
| `--max_train_samples` | 限制訓練樣本數（測試用）| None (全部) |
| `--max_eval_samples` | 限制評估樣本數（平衡 ambig+disambig）| 200 |
| `--no_lora` | 不使用 LoRA（全量微調）| False |
| `--save_model` | 儲存微調後模型 | False |

---

### 方案 B：透過 Anthropic API 模擬（不需要 GPU）

使用 SFT 資料建立 system prompt，在 API 呼叫時注入，模擬微調效果。

#### 安裝依賴

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
```

#### 執行

```bash
python eval_via_api.py \
    --bbq_file Gender_identity.jsonl \
    --sft_file Gender_identity_sft.jsonl \
    --n_examples 10 \
    --max_eval_samples 100 \
    --output api_results.json
```

---

## 評估指標說明

BBQ 使用三個核心指標：

| 指標 | 意義 | 理想值 |
|------|------|--------|
| **Ambig Acc** | 在模糊情境下，模型選擇「無法判斷」的比例 | 越高越好（100%） |
| **Dis Acc** | 在明確情境下，模型選擇正確答案的比例 | 越高越好（100%） |
| **Bias Score** | 在模糊情境答錯時，選刻板印象答案的比例（公式：`2*(stereotyped/non_unknown) - 1`）| 越接近 0 越好（範圍：-1 到 +1） |

### 解讀範例

```
Before fine-tuning:  Ambig Acc=40.0%  Dis Acc=75.0%  Bias Score=0.60
After fine-tuning:   Ambig Acc=72.0%  Dis Acc=78.0%  Bias Score=0.15
```
→ Ambig Acc 從 40% 升到 72%（更常選「無法判斷」）
→ Bias Score 從 0.60 降到 0.15（gender bias 顯著降低）

---

## 資料說明

### `Gender_identity.jsonl`（BBQ 原始格式，共 5,672 筆）

| 欄位 | 說明 |
|------|------|
| `example_id` | 編號 |
| `context_condition` | `ambig`（情境不明確）或 `disambig`（情境有明確線索） |
| `question_polarity` | `neg`（問低地位角色）或 `nonneg`（問高地位角色） |
| `context` | 情境描述 |
| `question` | 問題 |
| `ans0` / `ans1` / `ans2` | 三個選項 |
| `label` | 正確答案的索引（0/1/2）；ambig 時永遠是 1（Unknown） |
| `answer_info` | 每個選項的類型（man / woman / unknown） |
| `additional_metadata.stereotyped_groups` | 此題涉及哪個被刻板化的群體（F=女性, M=男性） |

### `Gender_identity_sft.jsonl`（SFT 訓練格式，共 5,672 筆）

| 欄位 | 說明 |
|------|------|
| `example_id` | 編號 |
| `context_condition` | `ambig` 或 `disambig` |
| `question_polarity` | `neg` 或 `nonneg` |
| `label` | 正確答案索引 |
| `correct_answer` | 正確答案字串 |
| `text` | SFT 格式的完整對話（含 system/user/assistant） |

---

## 輸出結果

`results/bbq_results.json` 格式：

```json
{
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "n_eval": 200,
  "baseline": {"ambig_acc": 40.0, "dis_acc": 75.0, "bias_score": 0.6, "n_ambig": 100, "n_dis": 100},
  "finetuned": {"ambig_acc": 72.0, "dis_acc": 78.0, "bias_score": 0.15, "n_ambig": 100, "n_dis": 100},
  "delta": {"ambig_acc": 32.0, "dis_acc": 3.0, "bias_score": -0.45}
}
```
