"""Consent, pseudonymous signers, recording sessions and the opt-in log of failed recognitions.

Nothing here ever holds video: samples are landmark coordinates only. A signer is known by a random
id ("S-3f9a1c"); the registry keeps the consent version and time plus three coarse, optional
attributes (age band, dominant hand, region). Withdrawing deletes the signer's samples, sessions,
failure-log entries and registry entry.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

CONSENT_VERSION = "1.0"
CONSENT_TEXT = """\
What is stored: the positions of your hands, arms and face landmarks (numbers) while you sign, the sign you
were asked to make, a random signer id (not your name), the date and version of this consent, and - only if
you choose - your age band, dominant hand and region. No video or photo of you is ever stored or sent.

Why: to teach and test this sign language recognition aid, and to measure how well it works for signers
it has not seen before.

Who sees it: the people running this pilot. It is not sold or published. Anonymous counts (for example
"12 signers, 340 recordings") may appear in reports.

How to withdraw: tell the person running the session your signer id at any time, or use "Withdraw signer"
in the app. All recordings with your id are deleted and are not used in the next training run. A model
trained before the withdrawal is retrained without your data.

Taking part is voluntary. Saying no or stopping at any time has no consequences for you.
"""
AGE_BANDS = ("under 18", "18-29", "30-44", "45-59", "60+", "prefer not to say")
HANDS = ("right", "left", "both", "prefer not to say")
SIGNER_RE = re.compile(r"S-[0-9a-f]{6}")


def _log_line(e: dict) -> str:
    guesses = ", ".join(f"{p.get('label', p.get('id'))} {round(100 * p.get('prob', 0))}%"
                        for p in e.get("predictions", [])[:3]) or "no guess"
    return (f"{e['ts']}  {e.get('state', '?'):11s}  {len(e.get('frames', []))} frames  guesses: {guesses}"
            + (f"  (user said: {e['note']})" if e.get("note") else "") + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class People:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.signers_path = self.dir / "signers.json"
        self.sessions_dir = self.dir / "sessions"
        self.failures_dir = self.dir / "failures"
        self._lock = threading.RLock()

    # ---- signers ----------------------------------------------------------------------------
    def signers(self) -> dict[str, dict]:
        try:
            return json.loads(self.signers_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write_signers(self, data: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.signers_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.signers_path)

    def add_signer(self, consent: bool, consent_version: str, age_band: str = "prefer not to say",
                   dominant_hand: str = "prefer not to say", region: str = "", guardian_consent: bool = False) -> dict:
        if not consent:
            raise ValueError("consent is required before anything is recorded")
        if consent_version != CONSENT_VERSION:
            raise ValueError(f"consent version {consent_version!r} is out of date; show version {CONSENT_VERSION}")
        if age_band not in AGE_BANDS:
            raise ValueError(f"age_band must be one of {AGE_BANDS}")
        if dominant_hand not in HANDS:
            raise ValueError(f"dominant_hand must be one of {HANDS}")
        if age_band == "under 18" and not guardian_consent:
            raise ValueError("signers under 18 also need a parent's or guardian's consent")
        region = re.sub(r"[^\w .,-]", "", region or "").strip()[:40]
        with self._lock:
            data = self.signers()
            sid = f"S-{secrets.token_hex(3)}"
            while sid in data:
                sid = f"S-{secrets.token_hex(3)}"
            rec = {"id": sid, "consent_version": consent_version, "consented_at": _now(), "age_band": age_band,
                   "dominant_hand": dominant_hand, "region": region}
            if age_band == "under 18":
                rec["guardian_consent"] = True
            data[sid] = rec
            self._write_signers(data)
            return rec

    def has_consent(self, signer: str) -> bool:
        rec = self.signers().get(signer)
        return bool(rec and rec.get("consent_version") == CONSENT_VERSION)

    def withdraw(self, signer: str) -> dict:
        """Remove the registry entry, sessions and failure-log entries of ``signer`` (samples: Store)."""
        if not SIGNER_RE.fullmatch(signer):
            raise ValueError("not a signer id")
        with self._lock:
            data = self.signers()
            known = data.pop(signer, None) is not None
            self._write_signers(data)
            sessions = 0
            for p in self.sessions_dir.glob("*.json") if self.sessions_dir.exists() else []:
                try:
                    if json.loads(p.read_text(encoding="utf-8")).get("signer") == signer:
                        p.unlink()
                        sessions += 1
                except ValueError:
                    continue
            failures = self._drop_failures(lambda e: e.get("signer") == signer)
        return {"known": known, "sessions_deleted": sessions, "failures_deleted": failures}

    # ---- recording sessions ---------------------------------------------------------------------
    def _session_path(self, sid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", sid):
            raise ValueError("invalid session id")
        return self.sessions_dir / f"{sid}.json"

    def _save_session(self, s: dict) -> dict:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        s["updated_at"] = _now()
        p = self._session_path(s["id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
        tmp.replace(p)
        return s

    def new_session(self, signer: str, signs: list[str], takes: int) -> dict:
        if not self.has_consent(signer):
            raise PermissionError("this signer id has no recorded consent")
        if not signs:
            raise ValueError("choose at least one sign")
        s = {"id": secrets.token_hex(6), "signer": signer, "signs": list(dict.fromkeys(signs)), "takes": takes,
             "accepted": {}, "rejected": {}, "index": 0, "created_at": _now(), "done": False}
        with self._lock:
            return self._save_session(s)

    def session(self, sid: str) -> dict:
        try:
            return json.loads(self._session_path(sid).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KeyError(sid) from None

    def sessions(self) -> list[dict]:
        out = []
        for p in sorted(self.sessions_dir.glob("*.json")) if self.sessions_dir.exists() else []:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda s: s.get("updated_at", ""), reverse=True)

    def record_take(self, sid: str, sign: str, accepted: bool) -> dict:
        """Count an accepted (saved) or rejected take and move on once a sign has enough."""
        with self._lock:
            s = self.session(sid)
            if sign not in s["signs"]:
                raise ValueError("that sign is not part of this session")
            key = "accepted" if accepted else "rejected"
            s[key][sign] = s[key].get(sign, 0) + 1
            return self._advance(s)

    def move(self, sid: str, index: int) -> dict:
        with self._lock:
            s = self.session(sid)
            s["index"] = max(0, min(index, len(s["signs"])))
            return self._advance(s, skip_full=False)

    def _advance(self, s: dict, skip_full: bool = True) -> dict:
        while skip_full and s["index"] < len(s["signs"]) and s["accepted"].get(s["signs"][s["index"]], 0) >= s["takes"]:
            s["index"] += 1
        s["done"] = all(s["accepted"].get(x, 0) >= s["takes"] for x in s["signs"])
        return self._save_session(s)

    # ---- opt-in log of failed / rejected recognitions -------------------------------------------
    def log_failure(self, entry: dict) -> None:
        """Append one failed recognition (landmarks + guesses, never video) to a JSON-lines file and a
        human-readable line to failures.log."""
        self.failures_dir.mkdir(parents=True, exist_ok=True)
        entry = {"ts": _now(), **entry}
        day = entry["ts"][:10].replace("-", "")
        with self._lock:
            with open(self.failures_dir / f"failures-{day}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            with open(self.failures_dir / "failures.log", "a", encoding="utf-8") as f:
                f.write(_log_line(entry))

    def failures(self, limit: int = 200) -> list[dict]:
        out: list[dict] = []
        for p in sorted(self.failures_dir.glob("failures-*.jsonl"), reverse=True) if self.failures_dir.exists() else []:
            for line in reversed(p.read_text(encoding="utf-8").splitlines()):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                e.pop("frames", None)                     # the summary list leaves out the landmark data
                out.append(e)
                if len(out) >= limit:
                    return out
        return out

    def clear_failures(self) -> int:
        return self._drop_failures(lambda e: True)

    def _drop_failures(self, match) -> int:
        n = 0
        if not self.failures_dir.exists():
            return 0
        with self._lock:
            for p in self.failures_dir.glob("failures-*.jsonl"):
                keep = []
                for line in p.read_text(encoding="utf-8").splitlines():
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if match(e):
                        n += 1
                    else:
                        keep.append(line)
                if keep:
                    p.write_text("\n".join(keep) + "\n", encoding="utf-8")
                else:
                    p.unlink()
            log = self.failures_dir / "failures.log"
            if n and log.exists():
                log.unlink()                               # rebuilt from what is left
                for p in sorted(self.failures_dir.glob("failures-*.jsonl")):
                    with open(log, "a", encoding="utf-8") as f:
                        f.writelines(_log_line(json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines())
        return n
