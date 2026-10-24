"""Backups of the data folder (vocabulary, samples, provenance, signers, sessions, history, trained model).

A backup is one zip named isl-backup-YYYYmmdd-HHMMSS.zip; only the newest ``keep`` are kept.
The app makes one a day while it runs (ISL_BACKUP_DAILY=0 turns that off); scripts/backup.py and
scripts/restore.py do it by hand.
"""
from __future__ import annotations

import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

PREFIX = "isl-backup-"


def list_backups(backup_dir: Path) -> list[Path]:
    return sorted(Path(backup_dir).glob(f"{PREFIX}*.zip"))


def make_backup(data_dir: Path, backup_dir: Path, keep: int = 7) -> Path:
    data_dir, backup_dir = Path(data_dir), Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = backup_dir / f"{PREFIX}{stamp}.zip"
    n = 1
    while out.exists():                                       # two backups in the same second
        out = backup_dir / f"{PREFIX}{stamp}-{n}.zip"
        n += 1
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(data_dir.rglob("*")):
            if p.is_file() and p.suffix not in (".tmp", ".part"):
                z.write(p, p.relative_to(data_dir).as_posix())
    tmp.replace(out)
    for old in list_backups(backup_dir)[:-keep] if keep > 0 else []:
        old.unlink()
    return out


def restore_backup(archive: Path, data_dir: Path, backup_dir: Path | None = None) -> tuple[int, Path | None]:
    """Replace the data folder's contents with the backup's. When the folder is not empty its current
    contents are first saved as one more backup in ``backup_dir`` (so a restore can be undone), then
    emptied - the folder itself stays, which matters when it is a Docker volume mount point.
    Returns (files restored, safety backup or None)."""
    archive, data_dir = Path(archive), Path(data_dir)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        bad = [n for n in names if n.startswith(("/", "\\")) or ".." in Path(n).parts or ":" in n]
        if bad or "vocab.json" not in names:
            raise ValueError("not an ISL backup (vocab.json missing or unsafe paths)")
        safety = None
        if data_dir.exists() and any(data_dir.iterdir()):
            safety = make_backup(data_dir, backup_dir or data_dir.parent / "backups", keep=0)
            for p in list(data_dir.iterdir()):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        data_dir.mkdir(parents=True, exist_ok=True)
        z.extractall(data_dir, names)
    return len(names), safety


class DailyBackup:
    """Background thread: makes a backup when the newest one is older than ``every`` seconds."""

    def __init__(self, data_dir: Path, backup_dir: Path, keep: int, every: float = 24 * 3600, check: float = 3600,
                 log=None):
        self.data_dir, self.backup_dir, self.keep, self.every, self.check = data_dir, backup_dir, keep, every, check
        self.log = log
        self._stop = threading.Event()

    def due(self) -> bool:
        last = list_backups(self.backup_dir)
        return not last or time.time() - last[-1].stat().st_mtime >= self.every

    def run_once(self) -> Path | None:
        if not (self.data_dir / "vocab.json").exists() or not self.due():
            return None
        out = make_backup(self.data_dir, self.backup_dir, self.keep)
        if self.log:
            self.log.info("backup", extra={"fields": {"file": out.name}})
        return out

    def start(self) -> "DailyBackup":
        def loop():
            while not self._stop.is_set():
                try:
                    self.run_once()
                except Exception:                              # never take the app down
                    if self.log:
                        self.log.exception("backup_failed")
                self._stop.wait(self.check)
        threading.Thread(target=loop, daemon=True, name="daily-backup").start()
        return self

    def stop(self) -> None:
        self._stop.set()
