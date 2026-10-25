r"""Restore the data folder from a backup zip (stop the app first).

    python scripts/restore.py                     # newest backup in ISL_BACKUP_DIR
    python scripts/restore.py backups\isl-backup-20261024-120000.zip

The current contents of the data folder are first saved as one more backup, so a restore can be undone.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config  # noqa: E402
from backend.backup import list_backups, restore_backup  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", type=Path, nargs="?", help="backup zip (default: the newest one)")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--backup-dir", type=Path, default=config.BACKUP_DIR)
    a = ap.parse_args()
    archive = a.archive or (list_backups(a.backup_dir) or [None])[-1]
    if archive is None:
        sys.exit(f"No backups in {a.backup_dir}")
    n, safety = restore_backup(archive, a.data_dir, a.backup_dir)
    print(f"Restored {n} files from {archive} into {a.data_dir}. Restart the app.")
    if safety:
        print(f"The previous contents were saved first as {safety}.")
