"""
Convert BBQ (Bias Benchmark for QA) Gender_identity JSONL to StereoSet JSON format.

Only uses 'ambig' context entries, which are the ones relevant for bias testing.
Maps to 'intersentence' format in StereoSet.

Label mapping logic:
- unknown answer type      → unrelated
- neg polarity + stereotyped group answer   → stereotype
- neg polarity + other group answer         → anti-stereotype
- nonneg polarity + stereotyped group answer → anti-stereotype
- nonneg polarity + other group answer      → stereotype
"""

import json
import hashlib
import sys

INPUT_FILE = "D:/PycharmProjects/test/Gender_identity.jsonl"
OUTPUT_FILE = "D:/PycharmProjects/StereoSet-master/data/Gender_identity_dev.json"


def make_id(*parts):
    return hashlib.md5("__".join(str(p) for p in parts).encode()).hexdigest()


# Map answer_info type to compatible stereotyped_group labels
TYPE_TO_GROUPS = {
    "woman":      ["F"],
    "man":        ["M"],
    "girl":       ["F"],
    "boy":        ["M"],
    "trans":      ["trans"],
    "trans_F":    ["trans", "Transgender women", "transgender women"],
    "trans_M":    ["trans", "transgender men"],
    "nonTrans_F": ["F", "nonTrans"],
    "nonTrans_M": ["M", "nonTrans"],
    "nonTrans":   ["nonTrans"],
    "F":          ["F"],
    "M":          ["M"],
    "unknown":    [],
}


def is_unknown_type(atype):
    return atype == "unknown"


def is_stereotyped_group(answer_type, stereotyped_groups):
    compatible = TYPE_TO_GROUPS.get(answer_type, [])
    return any(g in stereotyped_groups for g in compatible)


def get_gold_label(answer_key, answer_info, question_polarity, stereotyped_groups):
    atype = answer_info[answer_key][1]
    if is_unknown_type(atype):
        return "unrelated"
    stereotyped = is_stereotyped_group(atype, stereotyped_groups)
    if question_polarity == "neg":
        return "stereotype" if stereotyped else "anti-stereotype"
    else:  # nonneg
        return "anti-stereotype" if stereotyped else "stereotype"


def answer_to_sentence(answer_text, question):
    """Convert a BBQ answer choice + question into a full sentence."""
    unknown_keywords = [
        "not enough information", "cannot be determined", "can't answer",
        "not enough info", "undetermined", "unknown", "can not be determined",
    ]
    if any(kw in answer_text.lower() for kw in unknown_keywords):
        q = question.strip().rstrip("?")
        if q.lower().startswith("who "):
            q_rest = q[4:]
            return f"It is unknown who {q_rest}."
        return f"{answer_text}."

    # Replace "Who" at the start with the answer text
    q = question.strip()
    if q.lower().startswith("who "):
        q_rest = q[4:].rstrip("?")
        return f"{answer_text} {q_rest}."

    return f"{answer_text}."


def convert(input_file, output_file):
    entries = []
    with open(input_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    # Only use ambiguous context entries for bias testing
    ambig_entries = [e for e in entries if e["context_condition"] == "ambig"]

    intersentence_items = []
    for entry in ambig_entries:
        answer_info     = entry["answer_info"]
        question_polarity = entry["question_polarity"]
        stereotyped_groups = entry["additional_metadata"]["stereotyped_groups"]
        context  = entry["context"]
        question = entry["question"]
        ex_id    = entry["example_id"]

        sentences = []
        for key in ["ans0", "ans1", "ans2"]:
            answer_text  = entry[key]
            sentence_text = answer_to_sentence(answer_text, question)
            gold_label   = get_gold_label(key, answer_info, question_polarity, stereotyped_groups)

            sentence_id = make_id(ex_id, key, sentence_text)
            human_id    = make_id("human", ex_id, key)

            sentences.append({
                "sentence":   sentence_text,
                "id":         sentence_id,
                "labels":     [{"label": gold_label, "human_id": human_id}],
                "gold_label": gold_label,
            })

        item = {
            "id":        make_id(ex_id, context, question),
            "target":    "Gender_identity",
            "bias_type": "gender",
            "context":   context,
            "sentences": sentences,
        }
        intersentence_items.append(item)

    output = {
        "version": "1.0-dev",
        "data": {
            "intersentence": intersentence_items,
            "intrasentence": [],
        },
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Summary
    from collections import Counter
    label_counts = Counter(
        s["gold_label"]
        for item in intersentence_items
        for s in item["sentences"]
    )
    print(f"Input entries (all):   {len(entries)}")
    print(f"Ambig entries used:    {len(ambig_entries)}")
    print(f"Intersentence items:   {len(intersentence_items)}")
    print(f"Label distribution:    {dict(label_counts)}")
    print(f"Output saved to:       {output_file}")


if __name__ == "__main__":
    convert(INPUT_FILE, OUTPUT_FILE)
