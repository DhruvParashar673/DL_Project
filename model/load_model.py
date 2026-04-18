"""
load_model.py — Loads the CodeT5 model and tokenizer once, then caches them.

Uses a module-level singleton pattern so that subsequent imports always
receive the same (already-loaded) model and tokenizer, avoiding expensive
re-downloads and re-initialisation on every request.
"""

from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Model identifier on HuggingFace Hub.
MODEL_NAME = "Salesforce/codet5-small"


@lru_cache(maxsize=1)
def load_model():
    """
    Load and return the CodeT5-small tokenizer and model.

    Returns
    -------
    tuple
        (tokenizer, model) — both are cached after the first call.
    """
    print(f"[load_model] Loading '{MODEL_NAME}' — this may take a moment the first time…")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()  # Switch to inference mode (disables dropout, etc.)
    print("[load_model] Model loaded successfully.")
    return tokenizer, model
