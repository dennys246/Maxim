"""The one split of prefetch's text a prompt needs: what the user's own words produced, and what was read from disk.

A leaf, so the formatter (``runtime/prefetch.py``) and the prompt builder (``agents/``, which may not import
``runtime``) share the lead line instead of each spelling it."""

from __future__ import annotations

# How the guidance for a mentioned file that was not found opens.
NOT_FOUND_LEAD = "⚠ REQUESTED FILE(S) NOT FOUND: "


def split_not_found_guidance(text: str) -> tuple[str, str]:
    """``format_prefetch_context``'s text as (the guidance for files that were not found, everything else).

    The guidance holds only fixed wording and names from the line the user typed (prefetch runs for no other input),
    so the prompt shows it apart from what was read from disk, which is private. It opens the text and ends at the
    first blank line; a text that opens any other way is all "everything else", so it is all private."""
    if not text.startswith(NOT_FOUND_LEAD):
        return "", text
    guidance, _, rest = text.partition("\n\n")
    return guidance, rest
