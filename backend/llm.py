"""Optional grammar polish with the Anthropic Messages API.

Only the *gloss text* (sign labels, never video or landmarks) is sent, and only when the user
turns "AI grammar" on and ``ANTHROPIC_API_KEY`` is set on the server. Any failure, or an answer
that fails validation, returns ``None`` and the caller keeps the rule-based sentence.
"""
from __future__ import annotations

import os
import re

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM = (
    "You convert Indian Sign Language (ISL) gloss sequences into fluent English. "
    "ISL is topic-comment / subject-object-verb, puts time words first and question words last, "
    "has no copula (is/am/are), no articles and no verb inflection. Non-manual markers are given "
    "as flags: question (raised eyebrows), negation (head shake), affirm (nod). "
    "Rules: keep every number and every fingerspelled name exactly as given; do not add facts; "
    "do not drop meaning; keep it short. A draft from a rule-based system is provided; improve "
    "it if it is wrong or awkward, otherwise return it unchanged. "
    "Reply with the English sentence(s) only, no quotes, no explanation."
)


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _model() -> str:
    return os.environ.get("ISL_LLM_MODEL") or DEFAULT_MODEL


def _numbers(s: str) -> list[str]:
    return sorted(re.findall(r"\d+", s))


def _prompt(parts: list[dict], draft: str) -> str:
    lines = []
    for p in parts:
        g = " ".join(p.get("gloss", []))
        f = f"  [flags: {', '.join(p['flags'])}]" if p.get("flags") else ""
        lines.append(f"- {g}{f}")
    return "Gloss sequence (in signed order):\n" + "\n".join(lines) + f"\n\nDraft: {draft}\n\nEnglish:"


def valid(answer: str, draft: str) -> bool:
    a = answer.strip()
    if not a or len(a) > max(200, 4 * len(draft)) or "\n\n" in a:
        return False
    return _numbers(a) == _numbers(draft)


def refine(parts: list[dict], draft: str, client=None, timeout: float = 8.0) -> str | None:
    """Return a polished sentence or None. ``client`` is an httpx-like object (for tests)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or not parts:
        return None
    body = {
        "model": _model(),
        "max_tokens": 200,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": _prompt(parts, draft)}],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    try:
        if client is None:
            import httpx

            with httpx.Client(timeout=timeout) as c:
                r = c.post(API_URL, json=body, headers=headers)
        else:
            r = client.post(API_URL, json=body, headers=headers, timeout=timeout)
        if r.status_code != 200:
            return None
        data = r.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    except Exception:  # noqa: BLE001 - optional AI polish: network, JSON, timeout -> fall back to the rules
        return None
    text = text.strip().strip('"').strip()
    return text if valid(text, draft) else None
