r"""Back up the data folder (and the trained model in it) to a zip; keeps the newest 7.

    python scripts/backup.py                      # data dir and backup dir from ISL_DATA_DIR / ISL_BACKUP_DIR
    python scripts/backup.py --keep 14 --backup-dir D:\isl-backups
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config  # noqa: E402
from backend.backup import list_backups, make_backup  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--backup-dir", type=Path, default=config.BACKUP_DIR)
    ap.add_argument("--keep", type=int, default=config.BACKUP_KEEP)
    a = ap.parse_args()
    out = make_backup(a.data_dir, a.backup_dir, a.keep)
    print(f"Backup written: {out} ({out.stat().st_size / 1e6:.1f} MB); {len(list_backups(a.backup_dir))} kept in {a.backup_dir}")
