"""
predict.py — Uses the loaded CodeT5 model to generate improved code.

Exposes a single public function `generate_fix` that accepts raw Python
source code, feeds it through the model, and returns the model's
suggested improvement.
"""

import torch
from model.load_model import load_model


def generate_fix(code: str, max_length: int = 256) -> str:
    """
    Generate an improved version of the given code using CodeT5.

    The input is prefixed with ``"fix: "`` so the model treats it as a
    code-repair / refinement task.

    Parameters
    ----------
    code : str
        Raw Python source code to improve.
    max_length : int, optional
        Maximum number of tokens in the generated output (default 256).

    Returns
    -------
    str
        The model-generated improved code.
    """
    tokenizer, model = load_model()

    # Prepend the task prefix expected by CodeT5 for code refinement.
    input_text = "fix: " + code

    # Tokenize the input.
    input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=512)

    # Generate output (no gradient computation needed for inference).
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=max_length,
            num_beams=4,          # beam search for better quality
            early_stopping=True,
        )

    # Decode the generated token IDs back to a string.
    generated_code = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return generated_code
