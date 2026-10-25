"""Central configuration. Everything a deployment may change comes from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
SCENARIO_DIR = ROOT / "scenarios"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


# ---- deployment settings (environment variables) ------------------------------------------
DATA_DIR = Path(_env("ISL_DATA_DIR") or ROOT / "data")
# Optional access control. ISL_ACCESS_CODE: one shared code. ISL_ACCESS_TOKENS: "name:token,name2:token2"
# (per-user tokens). Both unset = open app, as for local use.
ACCESS_CODES = [c for c in [_env("ISL_ACCESS_CODE")] + [
    t.split(":", 1)[-1].strip() for t in _env("ISL_ACCESS_TOKENS").split(",") if t.strip()] if c]
CORS_ORIGINS = [o.strip() for o in _env("ISL_CORS_ORIGINS").split(",") if o.strip()]
MAX_UPLOAD_MB = _int("ISL_MAX_UPLOAD_MB", 64)          # dataset .zip import
MAX_JSON_KB = _int("ISL_MAX_JSON_KB", 2048)            # every other request body
LOG_LEVEL = (_env("ISL_LOG_LEVEL") or "WARNING").upper()   # INFO adds one JSON line per API request
BACKUP_DIR = Path(_env("ISL_BACKUP_DIR") or DATA_DIR.parent / "backups")
BACKUP_KEEP = _int("ISL_BACKUP_KEEP", 7)
BACKUP_DAILY = _env("ISL_BACKUP_DAILY", "1") != "0"
AUTH_MAX_FAILURES = _int("ISL_AUTH_MAX_FAILURES", 5)   # wrong codes per client before a lock-out
AUTH_LOCK_SECONDS = _int("ISL_AUTH_LOCK_SECONDS", 300)

# Sequence handling
RESAMPLE_STEPS = 24          # every sign is resampled to this many time steps
MAX_FRAMES = 400             # reject absurdly long uploads
MIN_PRESENT_FRAMES = 4       # need at least this many frames with a hand visible

# Training
MIN_SAMPLES_PER_SIGN = 3     # signs with fewer samples are excluded from training
DEFAULT_AUGMENT = 10         # synthetic copies generated per real sample
RANDOM_SEED = 7
# Also try the temporal 1D-CNN (needs PyTorch) in model selection; ISL_USE_CNN=0 keeps the classic models only.
USE_CNN = _env("ISL_USE_CNN", "1") != "0"
CNN_EPOCHS = _int("ISL_CNN_EPOCHS", 25)

VERSION = "2.1.0"
MODEL_FILES = ("hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task")

# Treat left-dominant signing as its mirror image (left-handed signers).
CANONICAL_HANDEDNESS = _env("ISL_CANONICAL_HANDEDNESS", "1") != "0"

# Confidence states for a recognised sign, used until scripts/evaluate.py --apply has calibrated them
# on held-out data (then data/models/thresholds.json wins). "rejected" = not understood.
DEFAULT_THRESHOLDS = {
    "reject_prob": 0.30,       # top probability below this: not understood
    "reject_novelty": 2.5,     # unlike anything taught (distance / normal distance) above this: not understood
    "confident_prob": 0.60,    # confident needs at least this probability ...
    "confident_margin": 0.10,  # ... this gap to the second guess ...
    "confident_novelty": 1.5,  # ... and to look like a taught example
    "calibrated": False,
}
