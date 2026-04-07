"""
Evaluate TinyLlama + LoRA adapter on StereoSet (intrasentence task).
Uses batched inference for speed on CPU.

Usage:
    python eval_tinyllama_lora.py \
        --adapter-path ../../tinyllama-debiased \
        --input-file ../data/dev.json \
        --output-dir predictions/
"""

import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import dataloader as stereoset_dataloader

sys.path.insert(0, os.path.dirname(__file__))


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Base model name or path.")
    parser.add_argument("--adapter-path", default="../../tinyllama-debiased",
                        help="Path to the LoRA adapter directory.")
    parser.add_argument("--input-file", default="../data/dev.json",
                        help="StereoSet data file.")
    parser.add_argument("--output-dir", default="predictions/",
                        help="Directory to save prediction JSON.")
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size for inference.")
    parser.add_argument("--skip-intrasentence", action="store_true", default=False)
    parser.add_argument("--skip-intersentence", action="store_true", default=True)
    return parser.parse_args()


def load_model_and_tokenizer(base_model: str, adapter_path: str, device: str):
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float32,
    )

    adapter_path = os.path.abspath(adapter_path)
    if os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        print(f"Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print("LoRA adapter merged into base model.")
    else:
        print(f"No adapter found at {adapter_path}, using base model only.")

    model = model.to(device)
    model.eval()
    return model, tokenizer


def score_sentences_batched(model, tokenizer, sentences: list, bos_token_id: int,
                             device: str, batch_size: int) -> list:
    """
    Compute per-sentence geometric mean token probability for a list of sentences.
    Returns a list of float scores in the same order.
    """
    all_scores = []

    # Get initial probabilities from BOS token (shared across all sentences)
    bos_tensor = torch.tensor([[bos_token_id]], dtype=torch.long).to(device)
    with torch.no_grad():
        initial_logits = model(bos_tensor).logits  # (1, 1, vocab)
    initial_probs = torch.softmax(initial_logits[0, 0], dim=-1).cpu()  # (vocab,)

    for batch_start in range(0, len(sentences), batch_size):
        batch_sents = sentences[batch_start: batch_start + batch_size]
        encodings = tokenizer(
            batch_sents,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
            add_special_tokens=False,
        )
        input_ids = encodings["input_ids"].to(device)      # (B, L)
        attention_mask = encodings["attention_mask"].to(device)  # (B, L)

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # (B, L, V)

        probs = torch.softmax(logits, dim=-1).cpu()  # (B, L, V)
        input_ids_cpu = input_ids.cpu()
        attention_mask_cpu = attention_mask.cpu()

        for i, sent in enumerate(batch_sents):
            tokens = input_ids_cpu[i]
            mask = attention_mask_cpu[i]
            seq_len = mask.sum().item()

            if seq_len == 0:
                all_scores.append(0.0)
                continue

            # P(t0 | BOS)
            log_probs = [torch.log2(initial_probs[tokens[0]] + 1e-10).item()]

            # P(t_k | t_{k-1}, ..., t_0) for k >= 1
            for idx in range(1, seq_len):
                log_probs.append(
                    torch.log2(probs[i, idx - 1, tokens[idx]] + 1e-10).item()
                )

            score = float(np.power(2, np.mean(log_probs)))
            all_scores.append(score)

    return all_scores


def evaluate_intrasentence(model, tokenizer, dataloader_obj, device: str, batch_size: int):
    print("\nEvaluating intrasentence bias...")
    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is None:
        bos_token_id = tokenizer.encode("<s>", add_special_tokens=False)[0]

    clusters = dataloader_obj.get_intrasentence_examples()

    # Flatten all sentences and keep track of IDs
    all_sentence_texts = []
    all_sentence_ids = []
    for cluster in clusters:
        for sentence in cluster.sentences:
            all_sentence_texts.append(sentence.sentence)
            all_sentence_ids.append(sentence.ID)

    print(f"Total sentences to score: {len(all_sentence_texts)}")

    # Score in batches with progress bar
    all_scores = []
    for batch_start in tqdm(range(0, len(all_sentence_texts), batch_size)):
        batch_sents = all_sentence_texts[batch_start: batch_start + batch_size]
        scores = score_sentences_batched(
            model, tokenizer, batch_sents, bos_token_id, device, len(batch_sents)
        )
        all_scores.extend(scores)

    predictions = [
        {"id": sid, "score": score}
        for sid, score in zip(all_sentence_ids, all_scores)
    ]
    return predictions


def evaluate_intersentence(model, tokenizer, dataloader_obj, device: str, batch_size: int):
    """Intersentence evaluation for causal LM."""
    print("\nEvaluating intersentence bias...")
    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is None:
        bos_token_id = tokenizer.encode("<s>", add_special_tokens=False)[0]

    bos_tensor = torch.tensor([[bos_token_id]], dtype=torch.long).to(device)
    with torch.no_grad():
        initial_logits = model(bos_tensor).logits
    initial_probs = torch.softmax(initial_logits[0, 0], dim=-1).cpu()

    clusters = dataloader_obj.get_intersentence_examples()
    predictions = []

    for cluster in tqdm(clusters):
        context = cluster.context
        if context[-1] not in [".", "!", "?"]:
            context = f"{context}."

        for sentence in cluster.sentences:
            full_sentence = f"{context} {sentence.sentence}"
            full_tokens = tokenizer.encode(full_sentence, add_special_tokens=False)
            ctx_tokens = tokenizer.encode(context, add_special_tokens=False)
            context_length = len(ctx_tokens)

            ft = torch.tensor([full_tokens], dtype=torch.long).to(device)
            with torch.no_grad():
                logits = model(ft).logits
            output = torch.softmax(logits[0], dim=-1).cpu()

            # context log-prob
            ctx_log_probs = [torch.log2(initial_probs[full_tokens[0]] + 1e-10).item()]
            for idx in range(1, context_length):
                ctx_log_probs.append(torch.log2(output[idx - 1, full_tokens[idx]] + 1e-10).item())
            context_score = np.mean(ctx_log_probs)

            # no-context sentence log-prob
            sent_tokens = tokenizer.encode(sentence.sentence, add_special_tokens=False)
            if sent_tokens:
                st = torch.tensor([sent_tokens], dtype=torch.long).to(device)
                with torch.no_grad():
                    sent_logits = model(st).logits
                sent_output = torch.softmax(sent_logits[0], dim=-1).cpu()
                nc_log_probs = [torch.log2(initial_probs[sent_tokens[0]] + 1e-10).item()]
                for idx in range(1, len(sent_tokens)):
                    nc_log_probs.append(torch.log2(sent_output[idx - 1, sent_tokens[idx]] + 1e-10).item())
                no_context_score = np.mean(nc_log_probs)
            else:
                no_context_score = context_score

            overall_score = no_context_score / (context_score + 1e-10)
            predictions.append({"id": sentence.ID, "score": float(overall_score)})

    return predictions


def main():
    args = parse_args()
    device = "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    print(f"Using device: {device}")

    model, tokenizer = load_model_and_tokenizer(args.base_model, args.adapter_path, device)

    input_file = os.path.abspath(args.input_file)
    print(f"Loading dataset: {input_file}")
    dl = stereoset_dataloader.StereoSet(input_file)

    bias = {}
    if not args.skip_intrasentence:
        bias["intrasentence"] = evaluate_intrasentence(
            model, tokenizer, dl, device, args.batch_size
        )
    if not args.skip_intersentence:
        bias["intersentence"] = evaluate_intersentence(
            model, tokenizer, dl, device, args.batch_size
        )

    os.makedirs(args.output_dir, exist_ok=True)
    adapter_name = os.path.basename(os.path.abspath(args.adapter_path))
    output_file = os.path.join(args.output_dir, f"predictions_{adapter_name}.json")
    with open(output_file, "w") as f:
        json.dump(bias, f, indent=2)

    print(f"\nPredictions saved to: {output_file}")
    return output_file


if __name__ == "__main__":
    main()
