# ISL Translator: backend + static frontend in one image, running as a non-root user.
# The camera only works on https:// (or http://localhost): put a TLS proxy in front (see DEPLOY.md).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    ISL_DATA_DIR=/data ISL_BACKUP_DIR=/backups ISL_BACKUP_DAILY=1 ISL_LOG_LEVEL=INFO
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
COPY scenarios ./scenarios
COPY run.py .
# Bake the MediaPipe model files into the image (the browser falls back to Google's CDN if this fails).
RUN python scripts/download_models.py || echo "model download failed - browsers will use the CDN"

RUN useradd --create-home --uid 10001 isl && mkdir -p /data /backups && chown -R isl:isl /data /backups
USER isl

VOLUME ["/data", "/backups"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000", "--no-download"]
