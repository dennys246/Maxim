"""The fallback text for a missing or unparseable model reply, moved out of ``agents/llm_fallback.py`` (B2 #1352) so
both loops answer a lost reply the same way: ``generate_llm_fallback`` (a humble "rephrase" template per question type,
after the two safe math evaluators, ``evaluate_simple_arithmetic`` and ``evaluate_unary_math``). The templates are
configurable through ``maxim.utils.prompts.get_fallback_responses``. No keyword answers (#1689).

When a reply is lost is decided here too (``reply_is_lost``: no reply, or not a parsed dict), with the reasoning the
fallback proposal carries (``LOST_REPLY_REASONING``) and the error a lost reply with no fallback becomes
(``LOST_REPLY_ERROR``); building the proposal is the worker's (``LLMWorker._process_request``).

``agents.llm_fallback`` re-exports every name; its ``ReasoningCarryover`` / ``ReasoningEntry`` and
``FallbackBehavior`` stay there.
"""

from __future__ import annotations

import re
from typing import Any

from maxim.utils.prompts import get_fallback_responses

#: The reasoning of a proposal built from the fallback text because the model's reply was lost.
LOST_REPLY_REASONING = "llm_fallback"

#: The error of a lost reply no fallback text applies to (the turn is an error proposal).
LOST_REPLY_ERROR = "Invalid LLM response"


def reply_is_lost(response: Any) -> bool:
    """Whether the model's reply is unusable as a whole: none (or empty), or not a parsed dict. Such a turn is answered
    with ``generate_llm_fallback``'s text (reasoning ``LOST_REPLY_REASONING``), or, when no fallback applies, is an
    error (``LOST_REPLY_ERROR``)."""
    return not response or not isinstance(response, dict)


# Simple arithmetic: "number operator number" (supports negatives, decimals, 'x' for multiply)
_ARITHMETIC_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/x^%])\s*(-?\d+(?:\.\d+)?)")

_SIMPLE_OPS: dict[str, Any] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "x": lambda a, b: a * b,
    "/": lambda a, b: a / b if b != 0 else float("nan"),
    "^": lambda a, b: a**b,
    "%": lambda a, b: a % b if b != 0 else float("nan"),
}

# Unary math: "square root of 25", "sqrt 25", "cube root of 8", "25 squared"
_UNARY_MATH_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:square\s*root\s*(?:of\s*)?|sqrt\s*|√\s*)(-?\d+(?:\.\d+)?)"), "sqrt"),
    (re.compile(r"(?:cube\s*root\s*(?:of\s*)?|cbrt\s*|∛\s*)(-?\d+(?:\.\d+)?)"), "cbrt"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*squared"), "squared"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*cubed"), "cubed"),
]

# Trailing binary op after unary: "... plus 3", "... + 3", "... minus 2", "... times 4"
_TRAILING_OP_PATTERN = re.compile(
    r"(?:plus|\+)\s*(-?\d+(?:\.\d+)?)|"
    r"(?:minus|-)\s*(-?\d+(?:\.\d+)?)|"
    r"(?:times|multiplied\s*by|\*|x)\s*(-?\d+(?:\.\d+)?)|"
    r"(?:divided\s*by|/)\s*(-?\d+(?:\.\d+)?)"
)


def evaluate_simple_arithmetic(text: str) -> str | None:
    """Evaluate a simple two-operand arithmetic expression safely.

    Handles: "1 + 1", "what is 5 * 3", "calculate 10 / 2", "1+1"
    Returns formatted answer string or None if not arithmetic.
    """
    match = _ARITHMETIC_PATTERN.search(text)
    if not match:
        return None

    left_str, op, right_str = match.groups()

    # Guard: reject chained expressions like "1 + 2 + 3"
    remainder = text[match.end() :].strip()
    if remainder and re.search(r"\d", remainder):
        return None

    try:
        left = float(left_str)
        right = float(right_str)
    except ValueError:
        return None

    op_func = _SIMPLE_OPS.get(op)
    if op_func is None:
        return None

    try:
        result = op_func(left, right)
    except (OverflowError, ZeroDivisionError):
        return None

    # NaN check (division by zero)
    if result != result:
        return "That operation is undefined (division by zero)."

    def _fmt(v: float) -> str:
        if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return f"{v:g}"

    display_op = "*" if op == "x" else op
    return f"{_fmt(left)} {display_op} {_fmt(right)} = {_fmt(result)}"


def evaluate_unary_math(text: str) -> str | None:
    """Evaluate unary math expressions, optionally followed by a binary op.

    Simple:   "square root of 25"           → "√25 = 5"
    Compound: "square root of 25 plus 3"    → "√25 + 3 = 8"
              "5 squared minus 10"           → "5² - 10 = 15"
    Returns formatted answer string or None if not a unary math pattern.
    """
    lower = text.lower()

    def _fmt(v: float) -> str:
        if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return f"{v:g}"

    for pattern, op_type in _UNARY_MATH_PATTERNS:
        match = pattern.search(lower)
        if not match:
            continue

        try:
            value = float(match.group(1))
        except ValueError:
            continue

        # Evaluate the unary operation
        if op_type == "sqrt":
            if value < 0:
                return "The square root of a negative number is not a real number."
            unary_result = value**0.5
            label = f"√{_fmt(value)}"
        elif op_type == "cbrt":
            unary_result = value ** (1 / 3) if value >= 0 else -((-value) ** (1 / 3))
            label = f"∛{_fmt(value)}"
        elif op_type == "squared":
            unary_result = value**2
            label = f"{_fmt(value)}²"
        elif op_type == "cubed":
            unary_result = value**3
            label = f"{_fmt(value)}³"
        else:
            continue

        # Check for trailing binary operation: "... plus 3", "... minus 2"
        remainder = lower[match.end() :].strip()
        trailing = _TRAILING_OP_PATTERN.search(remainder) if remainder else None

        if trailing:
            # Groups: (plus_val, minus_val, times_val, divide_val)
            groups = trailing.groups()
            if groups[0] is not None:
                rhs = float(groups[0])
                final = unary_result + rhs
                return f"{label} + {_fmt(rhs)} = {_fmt(final)}"
            elif groups[1] is not None:
                rhs = float(groups[1])
                final = unary_result - rhs
                return f"{label} - {_fmt(rhs)} = {_fmt(final)}"
            elif groups[2] is not None:
                rhs = float(groups[2])
                final = unary_result * rhs
                return f"{label} * {_fmt(rhs)} = {_fmt(final)}"
            elif groups[3] is not None:
                rhs = float(groups[3])
                if rhs == 0:
                    return "That operation is undefined (division by zero)."
                final = unary_result / rhs
                return f"{label} / {_fmt(rhs)} = {_fmt(final)}"

        # Simple unary — no trailing op
        return f"{label} = {_fmt(unary_result)}"

    return None


def generate_llm_fallback(
    request: Any,
    robot_name: str = "maxim",
) -> dict[str, Any] | None:
    """Generate a fallback response when LLM fails to produce valid JSON.

    Returns an action dict or None if no fallback is appropriate.
    """
    # Use triggering_input if provided (already validated by agent loop)
    latest_input = None
    if request.triggering_input:
        latest_input = request.triggering_input
    elif request.context.cli_inputs:
        for inp in request.context.cli_inputs:
            if inp and ("maxim" in inp.lower() or "reachy" in inp.lower()):
                latest_input = inp
                break

    if not latest_input:
        return None

    # Extract the question (strip wake words if present)
    question = latest_input.lower()
    for wake_word in ["maxim", "reachy"]:
        question = question.replace(wake_word, "")
    question = question.strip().lstrip(",").lstrip(":").strip()

    # Generate a humble fallback response
    default_responses = {
        "what": "I'm not sure how to answer '{question}'. Could you rephrase that or ask something else?",
        "how": "I'd need to think more about '{question}'. Is there something specific I can help with?",
        "why": "That's an interesting question about '{question}'. I'm still learning about many things.",
        "who": "I don't have enough information to answer '{question}' right now.",
        "where": "I'm not certain about '{question}'. Can I help with something else?",
        "when": "I don't have that information about '{question}'.",
    }
    generic_default = (
        "I heard your question about '{question}', but I'm having trouble processing it right now. "
        "Could you try rephrasing?"
    )

    fallback_config = get_fallback_responses()
    if not isinstance(fallback_config, dict):
        fallback_config = {}
    question_templates = fallback_config.get("question_types")
    generic_template = fallback_config.get("generic")

    fallback_responses = dict(default_responses)
    if isinstance(question_templates, dict):
        for key, template in question_templates.items():
            if template:
                fallback_responses[str(key)] = str(template)

    # Try simple arithmetic before generic question-type templates
    arithmetic_result = evaluate_simple_arithmetic(question)
    if arithmetic_result:
        return {
            "tool_name": "respond",
            "params": {"message": arithmetic_result},
        }

    # Try unary math (square root, cube root, squared, cubed)
    unary_result = evaluate_unary_math(question)
    if unary_result:
        return {
            "tool_name": "respond",
            "params": {"message": unary_result},
        }

    # Find matching question type: the question's first word(s), at a word boundary (D9, B2 #1352: a bare prefix
    # match made "whatever you like" a "what" question); "what's" still matches "what". A configured type that
    # ends in a non-word character ("how do ") keeps its plain prefix match: its own end is the boundary.
    for q_type, response in fallback_responses.items():
        boundary = r"(?!\w)" if q_type[-1:].isalnum() or q_type.endswith("_") else ""
        if q_type and re.match(re.escape(q_type) + boundary, question):
            try:
                response_text = response.format(question=question)
            except Exception:
                response_text = response
            return {
                "tool_name": "respond",
                "params": {"message": response_text},
            }

    # Generic fallback
    if not isinstance(generic_template, str) or not generic_template:
        generic_template = generic_default
    try:
        generic_text = generic_template.format(question=question[:50])
    except Exception:
        generic_text = generic_template
    return {
        "tool_name": "respond",
        "params": {
            "message": generic_text,
        },
    }
