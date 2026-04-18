"""
analyzer.py — Code analyzer for the Autonomous Code Review Agent.

Provides simple static-analysis heuristics that detect common Python
anti-patterns, uses a CodeT5 deep learning model to generate
an automatically improved version of the submitted code, and retrieves
relevant coding best practices via a RAG pipeline.
"""

import re
import ast
from typing import Any

from model.predict import generate_fix
from rag.retriever import retrieve_context


def _detect_range_len(code: str) -> list[dict[str, Any]]:
    """Detect `for ... in range(len(...))` and suggest `enumerate`."""
    issues: list[dict[str, Any]] = []
    pattern = re.compile(r"for\s+(\w+)\s+in\s+range\s*\(\s*len\s*\(\s*(\w+)\s*\)\s*\)")

    for match in pattern.finditer(code):
        idx_var = match.group(1)
        iterable = match.group(2)
        issues.append({
            "type": "range_len",
            "message": (
                f"Avoid `range(len({iterable}))`. "
                f"Use `enumerate({iterable})` instead for cleaner iteration."
            ),
            "old": match.group(0),
            "new": f"for {idx_var}, item in enumerate({iterable})",
        })

    return issues


def _detect_unused_variables(code: str) -> list[dict[str, Any]]:
    """
    Basic heuristic to detect unused variables.

    A variable is considered "unused" if it is assigned exactly once via a
    simple assignment (`name = ...`) and never referenced again anywhere
    else in the source text.  This is intentionally conservative — it won't
    catch every case but avoids false positives on attributes, subscripts, etc.
    """
    issues: list[dict[str, Any]] = []

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # If the code cannot be parsed, skip this check.
        return issues

    # Collect all simple assignment targets (top-level Name nodes).
    assigned: dict[str, int] = {}  # variable name -> line number
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] = target.lineno

    # Collect every Name reference in the entire AST.
    all_references: dict[str, int] = {}  # variable name -> count
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            all_references[node.id] = all_references.get(node.id, 0) + 1

    # A variable that appears only once (its assignment) is likely unused.
    for var, lineno in assigned.items():
        # Skip conventionally private / throwaway names.
        if var.startswith("_"):
            continue
        if all_references.get(var, 0) <= 1:
            issues.append({
                "type": "unused_variable",
                "message": (
                    f"Variable `{var}` (line {lineno}) is assigned but "
                    f"never used. Consider removing it."
                ),
                "variable": var,
            })

    return issues


def _apply_fixes(code: str, issues: list[dict[str, Any]]) -> str:
    """
    Apply automatic fixes for the detected issues and return the
    improved version of the code.
    """
    fixed = code

    # --- Fix range(len(...)) ---------------------------------------------------
    for issue in issues:
        if issue["type"] == "range_len":
            fixed = fixed.replace(issue["old"], issue["new"])

    # --- Remove unused variable assignments (simple single-line only) ----------
    unused_vars = [i["variable"] for i in issues if i["type"] == "unused_variable"]
    if unused_vars:
        new_lines: list[str] = []
        for line in fixed.splitlines():
            stripped = line.strip()
            # Only remove lines of the form `var = <expr>` (not augmented, not
            # unpacking, not part of a multi-line expression).
            is_unused_assignment = False
            for var in unused_vars:
                if re.match(rf"^{re.escape(var)}\s*=\s*.+$", stripped):
                    is_unused_assignment = True
                    break
            if not is_unused_assignment:
                new_lines.append(line)
        fixed = "\n".join(new_lines)

    return fixed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_code(code: str) -> dict[str, Any]:
    """
    Analyze the given Python source code for common issues.

    Parameters
    ----------
    code : str
        Raw Python source code submitted by the user.

    Returns
    -------
    dict
        {
            "issues": list of human-readable issue descriptions,
            "fixed_code": str with the automatically improved code,
            "context": list of relevant coding best practices (RAG)
        }
    """
    all_issues: list[dict[str, Any]] = []

    # Run each detection rule.
    all_issues.extend(_detect_range_len(code))
    all_issues.extend(_detect_unused_variables(code))

    # Build the human-readable list of issues.
    issue_messages = [issue["message"] for issue in all_issues]

    # Generate the improved code using the CodeT5 deep learning model.
    fixed_code = generate_fix(code)

    # Retrieve relevant best practices via the RAG pipeline.
    context = retrieve_context(code)

    # If no issues were found, let the user know.
    if not issue_messages:
        issue_messages = ["✅ No issues detected — your code looks good!"]

    return {
        "issues": issue_messages,
        "fixed_code": fixed_code,
        "context": context,
    }
