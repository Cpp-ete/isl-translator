# Deploying the ISL Translator over HTTPS

> **Nothing in this guide has been deployed or tested by the authors of this version.** Docker was not
> available on the build machine, so the container itself is also untested. Follow the steps, then run the
> checks at the end on your own deployment.

## Why HTTPS is not optional

Browsers only give a web page the camera on **`https://`** or on **`http://localhost`**. A phone opening
`http://192.168.1.20:8000` gets no camera at all. So any setup where people use their own phones or another
computer needs a real HTTPS address with a valid certificate.

What runs where:

- The **browser** does all the video work (MediaPipe hand/pose tracking). Video never leaves the device.
- The **server** (this app, Python) receives landmark numbers, recognises signs, stores recordings, consent
  records and the trained model in its data folder (`ISL_DATA_DIR`, `/data` in Docker).

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ISL_ACCESS_CODE` | empty (open) | One shared access code for every `/api` route except `/api/health`. Set this for any pilot. |
| `ISL_ACCESS_TOKENS` | empty | Per-user tokens instead: `nurse1:long-random-token,desk2:other-token`. |
| `ISL_DATA_DIR` | `./data` (`/data` in Docker) | Vocabulary, landmark recordings, consent records, sessions, trained model. |
| `ISL_BACKUP_DIR` | `<data>/../backups` (`/backups` in Docker) | Daily backups (zip). |
| `ISL_BACKUP_KEEP` | 7 | Backups kept. |
| `ISL_BACKUP_DAILY` | 1 | 0 turns the daily backup off. |
| `ISL_CORS_ORIGINS` | empty | Only needed if another web origin calls the API. |
| `ISL_MAX_UPLOAD_MB` | 64 | Largest dataset `.zip` accepted by Import. |
| `ISL_MAX_JSON_KB` | 2048 | Largest other request body. |
| `ISL_IMPORT_WORKERS` | CPUs - 2, max 6 | Processes used by the folder import (each about 300 MB). |
| `ISL_LOG_LEVEL` | WARNING (INFO in Docker) | INFO adds a JSON access log on stdout: method, route template, status, duration. No IPs, names, text or landmarks. |
| `ANTHROPIC_API_KEY` | empty | Optional AI grammar polish (only sign labels as text are sent). |

Generate an access code with `python -c "import secrets; print(secrets.token_urlsafe(16))"`. Wrong codes are
rate-limited (5 failures -> 5-minute lock-out per client).

---

## Path A: a free hosting tier with automatic HTTPS (demo / short pilot)

Hosts such as **Render** (web service from a Dockerfile) or **Hugging Face Spaces** (Docker Space) build the
`Dockerfile` in this repository and give you an `https://...` address with a certificate automatically.

**Read this first:** on their free tiers the disk is **not persistent** - the data folder is wiped when the
service restarts or sleeps (free services also sleep when idle). That is fine for a demo with a model you
upload after each start, but **not for collecting recordings or consent records**. For a pilot that collects
data use a paid persistent disk/volume, or Path B.

Steps (Render, as an example):

1. Put this project in a GitHub repository (the `.gitignore` keeps `data/` and backups out - keep it that way).
2. Render dashboard -> New -> Web Service -> connect the repository -> it detects the `Dockerfile`.
3. Environment: `ISL_ACCESS_CODE=<your code>`. The app listens on port **8000**; make the platform route to it
   (on Render, set the environment variable `PORT=8000`; on Hugging Face Spaces, put `app_port: 8000` in the
   Space's README header).
4. Health check path: `/api/health`.
5. Deploy, open the `https://...onrender.com` address, enter the access code.
6. Load your vocabulary and model: on your own computer use **Teach & Train -> Export dataset (.zip)**, then on
   the hosted app **Import app export (.zip)** and press **Train model**. (Exports contain landmark recordings
   and signer ids - treat them as personal data.)

## Path B: a college server behind Caddy or nginx (recommended for a pilot)

Needs: a Linux server the college runs, Docker + Docker Compose, a DNS name that points to the server
(for example `isl.college.example.in`) and ports 80/443 open to the users' network.

1. Copy the project to the server, create `.env` next to `docker-compose.yml`:
   ```
   ISL_ACCESS_CODE=<long random code>
   ```
2. `docker compose up -d --build` - the app now listens on `127.0.0.1:8000` only.
3. Put HTTPS in front with **one** of:

**Caddy** (gets and renews a Let's Encrypt certificate by itself) - `/etc/caddy/Caddyfile`:
```
isl.college.example.in {
    encode gzip
    reverse_proxy 127.0.0.1:8000
    header Strict-Transport-Security "max-age=31536000"
}
```
`sudo systemctl reload caddy`.

**nginx** + certbot:
```
server {
    listen 443 ssl http2;
    server_name isl.college.example.in;
    ssl_certificate     /etc/letsencrypt/live/isl.college.example.in/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/isl.college.example.in/privkey.pem;
    client_max_body_size 64m;                 # same as ISL_MAX_UPLOAD_MB
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto https;
        proxy_read_timeout 300s;              # training status polls, large imports
    }
}
server { listen 80; server_name isl.college.example.in; return 301 https://$host$request_uri; }
```
`sudo certbot --nginx -d isl.college.example.in`.

If the server is **intranet-only** (no public DNS), Let's Encrypt cannot issue a certificate. Use a certificate
from the college's own CA and install that CA on the pilot phones - otherwise phones will refuse the camera.

4. Backups: the container writes a daily zip to the `isl-backups` volume (newest 7). Also copy them off the
   server, e.g. a nightly `docker compose cp isl:/backups ./offsite-backups`. Restore:
   `docker compose run --rm isl python scripts/restore.py` (moves the current data aside first).
5. Updates: `git pull && docker compose up -d --build`. The data volume is kept.

## Checks after deploying (do these yourself)

- [ ] `https://<host>/api/health` returns `{"ok": true, ..., "access_control": true}`.
- [ ] `https://<host>/api/vocab` without the code returns 401.
- [ ] On a real Android phone (Chrome): open the address, enter the code, **Start camera** works, a sign is
      recognised, **Install app** / "Add to home screen" is offered.
- [ ] On an iPhone (Safari): camera works (installing as an app works differently on iOS; not tested).
- [ ] A backup appears in the backups volume within a day; a test restore on a copy works.
- [ ] Logs (`docker compose logs isl`) contain no names, sentences or landmark data.

Deploying the app does not make it suitable for medical, legal or exam communication. It stays an
assistive aid that recognises only the signs it was taught.
