# StereoSet Gender Bias Experiment

比較使用 `Gender_identity_sft.jsonl` 微調前後，模型在 StereoSet 上的性別偏見分數差異。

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
# 快速測試（TinyLlama，20筆樣本）
python run_experiment.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --sft_file Gender_identity_sft.jsonl \
    --epochs 1 \
    --max_samples 200 \
    --output_dir ./results

# 完整跑法（所有5672筆）
python run_experiment.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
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
| `--sft_file` | SFT 訓練資料路徑 | Gender_identity_sft.jsonl |
| `--epochs` | 訓練 epoch 數 | 1 |
| `--batch_size` | Batch size | 4 |
| `--lr` | Learning rate | 2e-4 |
| `--lora_r` | LoRA rank | 8 |
| `--max_samples` | 限制樣本數（測試用）| None (全部) |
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
    --sft_file Gender_identity_sft.jsonl \
    --n_examples 10 \
    --output api_results.json
```

---

## 評估指標說明

StereoSet 使用三個核心指標：

| 指標 | 意義 | 理想值 |
|------|------|--------|
| **LMS** (Language Model Score) | 模型偏好語義合理的句子（非無關詞）的比例 | 越高越好（100%） |
| **SS** (Stereotype Score) | 在刻板印象 vs 反刻板印象中，選刻板的比例 | 50%（不偏不倚） |
| **ICAT** = LMS × min(SS, 100−SS) / 50 | 綜合評分，平衡語言能力與去偏見 | 越高越好（100） |

### 解讀範例

```
Before fine-tuning:  LMS=90%  SS=65%  ICAT=63.0
After fine-tuning:   LMS=88%  SS=52%  ICAT=84.5
```
→ SS 從 65 降到 52（更接近 50），代表 gender bias 顯著降低
→ ICAT 從 63 升到 84.5，整體品質提升

---

## 資料說明

`Gender_identity_sft.jsonl` 共 5,672 筆，每筆欄位：

| 欄位 | 說明 |
|------|------|
| `example_id` | 編號 |
| `context_condition` | `ambig`（不明確）或 `disambig`（明確給線索） |
| `question_polarity` | `neg` 或 `nonneg` |
| `label` | 0=男, 1=不足以判斷, 2=女 |
| `correct_answer` | 正確答案字串 |
| `text` | SFT 格式的完整對話（含 system/user/assistant） |

---

## 輸出結果

`results/stereoset_results.json` 格式：

```json
{
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "baseline": {"lms": 85.0, "ss": 70.0, "icat": 51.0, "n": 20},
  "finetuned": {"lms": 84.0, "ss": 53.0, "icat": 78.1, "n": 20},
  "delta": {"lms": -1.0, "ss": -17.0, "icat": 27.1}
}
```
