# Deployment Guide — NetElixir AIgnition

Before deploying, two things were fixed in this codebase so it isn't hard-coded to one machine:
- `src/server.py` and `src/train.py` previously hard-coded `/Users/underxcore/Desktop/NetElixir/...` for `DATA_DIR`, `MODEL_PATH`, and the frontend `dist/` path. They now resolve paths relative to the repo and respect `DATA_DIR` / `MODEL_PATH` env vars as overrides.
- `GROQ_API_KEY` is read from the environment (`.env` locally via `python-dotenv`, or a real env var in production) — never commit the key.

There are three deployment paths below, easiest first.

---

## Option A — Docker (recommended)

A `Dockerfile` and `docker-compose.yml` are included. The image:
1. Builds the React frontend (`frontend/`) with Vite into static assets.
2. Installs Python deps and copies `src/`, the trained `pickle/model.pkl`, and the dataset.
3. Serves everything (API + static dashboard) from one FastAPI/Uvicorn process on port 8000.

```bash
# Build & run
export GROQ_API_KEY="your_key_here"   # optional — falls back to rule-based insights if unset
docker compose up --build -d

# Check it's up
curl http://localhost:8000/api/health
```

Open `http://<server-ip>:8000/` in a browser — same dashboard as local dev, no separate frontend server needed.

To retrain the model inside the container (e.g. after refreshing `dataset/`):
```bash
docker compose exec aignition python3 src/train.py
docker compose restart aignition
```

**Pushing to a registry** (for deploying to a VM, ECS, Cloud Run, etc.):
```bash
docker build -t <your-registry>/aignition:latest .
docker push <your-registry>/aignition:latest
```

---

## Option B — Single VM / bare server (no Docker)

For a plain Linux VM (EC2, DigitalOcean droplet, etc.):

```bash
# 1. Clone/copy the repo onto the server
git clone <repo-url> NetElixir && cd NetElixir   # or scp the folder over

# 2. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Build the frontend
cd frontend && npm ci && npm run build && cd ..
# This produces frontend/dist/, which server.py serves automatically.

# 4. Set the Groq key (optional)
echo 'GROQ_API_KEY=your_key_here' > .env

# 5. Train the model (writes pickle/model.pkl)
python3 src/train.py

# 6. Run the server behind a process manager (don't just leave it in a terminal)
```

Use a process supervisor so it survives reboots/crashes. Simplest is `systemd`:

```ini
# /etc/systemd/system/aignition.service
[Unit]
Description=NetElixir AIgnition
After=network.target

[Service]
WorkingDirectory=/opt/NetElixir
ExecStart=/opt/NetElixir/.venv/bin/python3 src/server.py
Restart=always
EnvironmentFile=/opt/NetElixir/.env
User=www-data

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now aignition
```

Put **nginx** (or Caddy) in front for TLS + a real domain:
```nginx
server {
    listen 443 ssl;
    server_name forecast.yourdomain.com;
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
    }
}
```

---

## Option C — Managed PaaS (Render / Railway / Fly.io)

These platforms build directly from the `Dockerfile` in Option A — no extra config needed beyond:
1. Point the service at this repo.
2. Set build = Docker, exposed port = `8000`.
3. Add `GROQ_API_KEY` as a secret/environment variable in the platform's dashboard.
4. Deploy. The platform handles TLS, scaling, and restarts for you.

This is the lowest-effort path if you don't want to manage a VM.

---

## Operational notes for any option

- **Retraining**: `pickle/model.pkl` is a static snapshot. Re-run `python3 src/train.py` (with fresh CSVs in `dataset/`) whenever you want the model to pick up new data, then restart the server process so it reloads the pickle.
- **Health check**: `GET /api/health` → `{"status":"healthy"}` — wire this into your load balancer / uptime monitor.
- **Secrets**: only `GROQ_API_KEY` is sensitive. Never commit `.env`; it's already meant to be environment-only.
- **CORS**: `server.py` currently allows `allow_origins=["*"]`. Fine for a single-origin deployment (frontend served from the same FastAPI app, as configured here); tighten this to your real domain if you ever split frontend and backend onto different hosts.
- **Scaling**: the FastAPI app loads the pickle from disk per-process (cached via `get_pipeline()`), so it's safe to run multiple Uvicorn workers (`uvicorn src.server:app --workers 4`) or multiple container replicas behind a load balancer — there's no shared mutable state.
