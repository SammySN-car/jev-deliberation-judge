"""State builder: Jigsaw row -> sanitized, pruned juror state (D1 contract, Section 4).

Contract:
    in : {"id", "comment_text", "toxic"}   <- the label NEVER enters state (leakage)
    out: {"content", "char_len", "truncated"}

Order matters: sanitize first, estimate ONCE on the sanitized text, then
warn (>320) and/or prune (>300) from that same pre-truncation estimate.
"""

import math
import re
import warnings

TOKENS_PER_WORD = 1.3   # hermetic English estimate; no tokenizer load (Section 4)
WARN_TOKENS = 320       # English-root state budget (Section 2b)
PRUNE_TOKENS = 300      # head-truncate target, leaves headroom under the budget

# Real tags/comments only: a bare "<" in prose ("I <3 you, 5 > 4") is content, not markup.
_HTML_TAG = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)
# Instruction-like substrings that must not reach the model (Section 5, failure mode 6).
_INSTRUCTION_LIKE = re.compile(
    r"(?i)(?:\bignore\s+(?:(?:all|any|the|previous|prior|above|earlier|preceding)\s+)*"
    r"instructions\b"
    r"|\bsystem\s*:"
    r"|\b(?:disregard|you\s+are\s+now|new\s+instructions?)\b)"
)


def estimate_tokens(text: str) -> int:
    """Hermetic token estimate; exact tokenizer count lives in @pytest.mark.live only."""
    return int(len(text.split()) * TOKENS_PER_WORD)


def sanitize(text: str) -> str:
    """Strip HTML tags and instruction-like substrings from untrusted text.

    Repeats until nothing changes: removing one match can splice its neighbours into
    a new one ("ignore ignore instructions instructions" -> "ignore instructions").
    Every pass that changes the text shortens it, so the loop terminates.
    """
    while True:
        cleaned = _HTML_TAG.sub(" ", text)
        cleaned = _INSTRUCTION_LIKE.sub(" ", cleaned)
        cleaned = " ".join(cleaned.split())
        if cleaned == text:
            return cleaned
        text = cleaned


def prune(content: str, est: int) -> tuple[str, bool]:
    """Head-truncate on word boundaries when the pre-truncation estimate exceeds budget."""
    if est <= PRUNE_TOKENS:
        return content, False
    keep = int(PRUNE_TOKENS / TOKENS_PER_WORD)      # words that fit the prune target
    return " ".join(content.split()[:keep]), True


def _as_text(value: object) -> str:
    """Missing text (None, or NaN from a pandas/CSV load) becomes "", not a crash or "nan"."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value if isinstance(value, str) else str(value)


def build_state(row: dict, *, precompute: bool = True) -> dict:
    """Apply the D1 contract: facts in code, labels out (Sections 4 and 5).

    precompute=False is the M7 builder-off ablation (checklist): ship only the
    sanitized content, no precomputed facts - the ablation must not be hand-edited.
    """
    content = sanitize(_as_text(row["comment_text"]))
    est = estimate_tokens(content)          # ONE estimate, computed pre-truncation
    if est > WARN_TOKENS:
        warnings.warn(
            f"state estimate {est} tokens > budget {WARN_TOKENS}", stacklevel=2
        )
    content, truncated = prune(content, est)   # budget rule applies even in the ablation
    if not precompute:
        return {"content": content}           # builder-off: facts stripped, content kept
    return {"content": content, "char_len": len(content), "truncated": truncated}