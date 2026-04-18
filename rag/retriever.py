"""
retriever.py — RAG module for retrieving relevant coding best practices.

Uses sentence-transformers (all-MiniLM-L6-v2) to embed a curated knowledge
base of Python coding best practices and FAISS for fast similarity search.
The index is built once on first import and reused for all subsequent queries.
"""

import numpy as np
import faiss
from functools import lru_cache
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Knowledge base: curated coding best practices
# ---------------------------------------------------------------------------

BEST_PRACTICES: list[str] = [
    "Use list comprehensions instead of manual for-loops for simple "
    "transformations — they are more concise and often faster.",

    "Prefer `enumerate()` over `range(len(...))` when you need both the "
    "index and the value during iteration.",

    "Avoid mutable default arguments (e.g., `def f(x=[])`) because they "
    "persist across calls. Use `None` as default and create the mutable "
    "object inside the function body.",

    "Use `with` statements (context managers) when working with files or "
    "resources so they are properly closed even if an exception occurs.",

    "Follow PEP 8 naming conventions: `snake_case` for functions and "
    "variables, `PascalCase` for classes, and `UPPER_CASE` for constants.",

    "Remove unused imports and variables to keep the code clean, reduce "
    "memory usage, and avoid confusion for future readers.",

    "Use f-strings (e.g., `f'Hello {name}'`) instead of `str.format()` or "
    "`%` formatting for better readability and performance in Python 3.6+.",

    "Write docstrings for every public function and class to document "
    "their purpose, parameters, and return values.",

    "Catch specific exceptions rather than bare `except:` or "
    "`except Exception:` to avoid silently swallowing unexpected errors.",

    "Break long functions into smaller, well-named helper functions. Each "
    "function should do one thing and do it well (Single Responsibility).",
]


# ---------------------------------------------------------------------------
# Model + index (singleton, built once)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _build_index() -> tuple:
    """
    Load the sentence-transformer model, embed the best-practices
    knowledge base, and build a FAISS index.

    Returns
    -------
    tuple
        (SentenceTransformer model, FAISS index)
    """
    print("[retriever] Loading sentence-transformer model…")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Compute embeddings for every best practice.
    embeddings = model.encode(BEST_PRACTICES, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    # Build a flat (brute-force) L2 index — perfectly fine for <100 items.
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print(f"[retriever] FAISS index built with {index.ntotal} entries.")
    return model, index


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve_context(query: str, top_k: int = 2) -> list[str]:
    """
    Retrieve the most relevant coding best practices for a given query.

    Parameters
    ----------
    query : str
        The user's code (or any text) to match against the knowledge base.
    top_k : int, optional
        Number of best practices to return (default 2).

    Returns
    -------
    list[str]
        The top-k most relevant best-practice strings.
    """
    model, index = _build_index()

    # Embed the query.
    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")

    # Search the FAISS index.
    _distances, indices = index.search(query_embedding, top_k)

    # Map indices back to best-practice text.
    results = [BEST_PRACTICES[i] for i in indices[0] if i < len(BEST_PRACTICES)]
    return results
