"""
train.py — Fine-tune CodeT5-small on a code-correction dataset.

Trains the Salesforce/codet5-small model to map buggy Python code to its
fixed version using the HuggingFace Trainer API.

Usage:
    python -m model.train                    # from project root
    python model/train.py                    # also works standalone

Outputs:
    ./codet5-finetuned/   — saved model + tokenizer after training
"""

import json
import os
import numpy as np
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# ─── Constants ───────────────────────────────────────────────────────────────

MODEL_NAME = "Salesforce/codet5-small"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "codet5-finetuned")
MAX_INPUT_LENGTH = 256
MAX_TARGET_LENGTH = 256
TASK_PREFIX = "fix: "

# ─── Dummy Dataset ───────────────────────────────────────────────────────────
# In production, replace this with a real dataset (e.g. loaded from a JSON
# file or HuggingFace datasets hub).  Each example maps buggy code → fixed
# code.

DUMMY_DATA = [
    {
        "input": "def add(a, b):\n    return a - b",
        "output": "def add(a, b):\n    return a + b",
    },
    {
        "input": "for i in range(10)\n    print(i)",
        "output": "for i in range(10):\n    print(i)",
    },
    {
        "input": "def greet(name):\n    print('Hello' + name)",
        "output": "def greet(name):\n    print('Hello ' + name)",
    },
    {
        "input": "x = [1, 2, 3]\nprint(x[3])",
        "output": "x = [1, 2, 3]\nprint(x[2])",
    },
    {
        "input": "def is_even(n):\n    return n % 2 == 1",
        "output": "def is_even(n):\n    return n % 2 == 0",
    },
    {
        "input": "class Dog:\n    def __init__(self, name):\n        self.name = Name",
        "output": "class Dog:\n    def __init__(self, name):\n        self.name = name",
    },
    {
        "input": "import math\nprint(math.sqr(16))",
        "output": "import math\nprint(math.sqrt(16))",
    },
    {
        "input": "def factorial(n):\n    if n == 0:\n        return 0\n    return n * factorial(n - 1)",
        "output": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n - 1)",
    },
    {
        "input": "nums = [1, 2, 3]\nfor n in nums:\n    nums.append(n * 2)",
        "output": "nums = [1, 2, 3]\nresult = [n * 2 for n in nums]",
    },
    {
        "input": "def divide(a, b):\n    return a / b",
        "output": "def divide(a, b):\n    if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a / b",
    },
    {
        "input": "f = open('data.txt')\ndata = f.read()",
        "output": "with open('data.txt') as f:\n    data = f.read()",
    },
    {
        "input": "result = []\nfor i in range(10):\n    result.append(i ** 2)\nprint(result)",
        "output": "result = [i ** 2 for i in range(10)]\nprint(result)",
    },
]


# ─── Helpers ─────────────────────────────────────────────────────────────────


def build_dataset(data: list[dict]) -> tuple[Dataset, Dataset]:
    """
    Convert a list of {"input": ..., "output": ...} dicts into HuggingFace
    Dataset objects for training and evaluation.

    Uses an 80/20 split.
    """
    dataset = Dataset.from_list(data)
    split = dataset.train_test_split(test_size=0.2, seed=42)
    return split["train"], split["test"]


def preprocess(examples, tokenizer):
    """
    Tokenize inputs (with task prefix) and targets for Seq2Seq training.
    """
    inputs = [TASK_PREFIX + inp for inp in examples["input"]]
    targets = examples["output"]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        padding="max_length",
        truncation=True,
    )

    labels = tokenizer(
        targets,
        max_length=MAX_TARGET_LENGTH,
        padding="max_length",
        truncation=True,
    )

    # Replace pad token ids in labels with -100 so they are ignored by the loss
    label_ids = labels["input_ids"]
    label_ids = [
        [(tok if tok != tokenizer.pad_token_id else -100) for tok in ids]
        for ids in label_ids
    ]
    model_inputs["labels"] = label_ids

    return model_inputs


def compute_metrics(eval_pred, tokenizer, bleu_metric):
    """
    Compute BLEU score on decoded predictions vs. references.
    """
    predictions, labels = eval_pred

    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # Replace -100 in labels (used for padding) with pad_token_id before decoding
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Strip whitespace
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]

    # BLEU expects a list of references for each prediction
    result = bleu_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
    )

    return {"bleu": round(result["bleu"], 4)}


# ─── Main Training Pipeline ─────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("  CodeT5 Fine-Tuning for Code Correction")
    print("=" * 60)

    # 1. Load tokenizer and model
    print("\n[1/5] Loading tokenizer and model…")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    print(f"      Model: {MODEL_NAME}")
    print(f"      Parameters: {model.num_parameters():,}")

    # 2. Prepare dataset
    print("\n[2/5] Preparing dataset…")
    train_dataset, eval_dataset = build_dataset(DUMMY_DATA)
    print(f"      Train samples: {len(train_dataset)}")
    print(f"      Eval samples:  {len(eval_dataset)}")

    # 3. Tokenize
    print("\n[3/5] Tokenizing…")
    train_dataset = train_dataset.map(
        lambda ex: preprocess(ex, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        lambda ex: preprocess(ex, tokenizer),
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    # 4. Set up training
    print("\n[4/5] Configuring trainer…")

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_steps=5,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        fp16=False,  # set True if GPU supports it
        report_to="none",  # disable W&B / MLflow
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    bleu_metric = evaluate.load("bleu")

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda eval_pred: compute_metrics(
            eval_pred, tokenizer, bleu_metric
        ),
    )

    # 5. Train!
    print("\n[5/5] Starting training…\n")
    trainer.train()

    # ── Save final model ─────────────────────────────────────────────────
    final_path = os.path.join(OUTPUT_DIR, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\n✓ Model and tokenizer saved to: {os.path.abspath(final_path)}")

    # ── Quick sanity check ───────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Sanity Check — Inference on a sample")
    print("─" * 60)

    test_input = "def add(a, b):\n    return a - b"
    input_ids = tokenizer.encode(
        TASK_PREFIX + test_input, return_tensors="pt", truncation=True, max_length=MAX_INPUT_LENGTH
    )
    output_ids = model.generate(input_ids, max_length=MAX_TARGET_LENGTH, num_beams=4)
    prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print(f"\n  Input (buggy):\n    {test_input}")
    print(f"\n  Output (fixed):\n    {prediction}")
    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
