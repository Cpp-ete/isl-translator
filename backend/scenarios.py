"""Setting-specific phrase lists ("scenarios": hospital desk, bank, college office ...).

A scenario is a JSON file in scenarios/: {"id", "title", "description", "phrases": [...]}. Each phrase
is planned with the Text -> Sign planner and checked against what the app can actually show:
  "ok"      every sign has a recording, no fingerspelling needed
  "spelled" needs fingerspelling for some words (letters are recorded)
  "missing" some words have no sign and cannot be spelled, or a planned sign has no recording
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import reverse


def load(folder: Path) -> list[dict]:
    out = []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(s.get("phrases"), list) and re.fullmatch(r"[a-z0-9_]+", str(s.get("id", ""))):
            out.append({"id": s["id"], "title": str(s.get("title", s["id"])), "description": str(s.get("description", "")),
                        "phrases": [str(x)[:200] for x in s["phrases"]][:100]})
    return out


def phrase_status(text: str, vocab: dict[str, dict], counts: dict[str, int]) -> dict:
    plan = reverse.plan(text, vocab)
    no_rec = sorted({s["label"] for s in plan["signs"] if not counts.get(s["id"])})
    spelled = sorted({s["word"] for s in plan["signs"] if s["spelled"]})
    missing = plan["unknown"] + no_rec
    status = "missing" if missing or not plan["signs"] else "spelled" if spelled else "ok"
    return {"text": text, "status": status, "gloss": plan["gloss"], "missing": missing, "spelled": spelled}


def check(scenarios: list[dict], vocab: dict[str, dict], counts: dict[str, int]) -> list[dict]:
    return [{**s, "phrases": [phrase_status(p, vocab, counts) for p in s["phrases"]]} for s in scenarios]
