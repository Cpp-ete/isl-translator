"""Start the ISL translator:  python run.py  ->  http://localhost:8000

Options:
  --open               open the app in your browser
  --no-download        do not try to fetch the MediaPipe model files at start-up
  --ssl-keyfile/--ssl-certfile   serve HTTPS (needed for the camera when the app is not on localhost)

Settings come from environment variables (see README "Configuration"): ISL_DATA_DIR, ISL_ACCESS_CODE,
ISL_ACCESS_TOKENS, ISL_CORS_ORIGINS, ISL_MAX_UPLOAD_MB, ISL_MAX_JSON_KB, ISL_LOG_LEVEL, ISL_BACKUP_DIR,
ISL_BACKUP_KEEP, ISL_BACKUP_DAILY.
"""
import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def ensure_models(download: bool) -> None:
    from backend import config

    sys.path.insert(0, str(ROOT / "scripts"))
    import download_models

    models = ROOT / "frontend" / "models"
    missing = [m for m in config.MODEL_FILES if not (models / m).exists()] + download_models.wasm_missing()
    if not missing:
        return
    if not download:
        print(f"  MediaPipe files missing ({', '.join(missing)}): the browser will load them from the CDN.")
        return
    print(f"  Fetching MediaPipe files once ({', '.join(missing)}) ...")
    if download_models.fetch_all(models, timeout=25, quiet=True):
        print("  MediaPipe files stored in frontend/ - the app now works offline.")
    else:
        print("  No internet for the download: the browser will fetch them from the CDN on first camera start.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--ssl-keyfile")
    ap.add_argument("--ssl-certfile")
    args = ap.parse_args()
    ensure_models(not args.no_download)
    scheme = "https" if args.ssl_keyfile else "http"
    # nosec B104: '0.0.0.0' is only compared here; the default host is 127.0.0.1 (see DEPLOY.md for --host)
    url = f"{scheme}://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"  # nosec B104
    print(f"\n  ISL Translator running at  {url}\n")
    if args.open:
        threading.Thread(target=lambda: (time.sleep(1.5), webbrowser.open(url)), daemon=True).start()
    from backend import config
    from backend.app import app, log
    from backend.backup import DailyBackup

    if config.BACKUP_DAILY:            # one backup a day of the data folder, newest ISL_BACKUP_KEEP kept
        app.state.backup = DailyBackup(config.DATA_DIR, config.BACKUP_DIR, config.BACKUP_KEEP, log=log).start()
    if config.ACCESS_CODES:
        print("  Access code required (ISL_ACCESS_CODE / ISL_ACCESS_TOKENS is set).")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                ssl_keyfile=args.ssl_keyfile, ssl_certfile=args.ssl_certfile)
