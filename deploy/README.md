# Deployment — RAG Dataset Chatbot (bonus-track web app + Streamlit)

Public showpiece: **FastAPI backend (`api/`) + vanilla-JS dark UI (`webui/`)**, deployed on
the Oracle VPS next to the graded Streamlit app, exposed through the user's Cloudflare tunnel.

```
Mac ──rsync──▶ Oracle VPS (opc@100.105.42.65, aarch64, Oracle Linux 9)
                ├─ rag-api.service         uvicorn  0.0.0.0:8020   (FastAPI + webui)
                ├─ rag-streamlit.service   streamlit 0.0.0.0:8502  (graded spec UI)
                ├─ rag-quicktunnel.service cloudflared quick tunnel → 127.0.0.1:8020
                └─ ollama.service          127.0.0.1:11434 (LFM2-1.2B + llama3.2:3b)
```

## Why ports 8020 / 8502 (NOT 8000 / 8501)

Those two ports are **already occupied on this VPS**:
- `8000/tcp` — a pre-existing `python3 -m http.server` (pid service on 0.0.0.0)
- `8501/tcp` — the pre-existing **voltage-lens** Streamlit dashboard (`voltage-lens.service`,
  fronted by `voltage.sometunnel.online`)

So this deployment uses **API = 8020**, **Streamlit = 8502**. Both bind `0.0.0.0` so the
Cloudflare tunnel can reach them from **either connector** (the VPS *or* the Raspberry Pi)
via the VPS's Tailscale IP `100.105.42.65`. Oracle Cloud's default-deny security list means
these ports are **not** reachable from the open internet — only via the tailnet/tunnel.

## Deploy (from the Mac)

```bash
cd ~/developer/rag-dataset-chatbot
bash deploy/deploy_vps.sh
```

The script: rsyncs (excluding `.venv`, `.git`, `chroma_db`, `.env`, caches) → installs `uv`
on the VPS if missing → creates/refreshes `.venv` (Python 3.12) with `requirements.txt` +
`api/requirements-api.txt` → writes a `.env` **template only if missing** (never overwrites
the real one) → builds the vector index via `scripts/build_index.py` → installs/starts the
three systemd units → prints the health JSON and the current trycloudflare URL.

## Services & logs (on the VPS)

```bash
systemctl status rag-api rag-streamlit rag-quicktunnel
sudo systemctl restart rag-api            # restart just the web API
journalctl -u rag-api -f                  # API logs
journalctl -u rag-streamlit -f            # Streamlit logs
journalctl -u rag-quicktunnel -n 50 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

Local (on-VPS) smoke checks:

```bash
curl -s localhost:8020/api/health | python3 -m json.tool
curl -s -X POST localhost:8020/api/chat -H 'Content-Type: application/json' \
     -d '{"question":"What are the library timings?","provider":"mock"}'
curl -sI localhost:8502 | head -1        # HTTP/1.1 200 OK => Streamlit up
```

From the Mac (tailnet path — exactly what a tunnel connector would use):

```bash
curl -s http://100.105.42.65:8020/api/health
```

## Public URLs

### Status: the dashboard path is the ONLY working public path right now

**Quick tunnels (trycloudflare.com) do not currently work from this VPS.** Verified
extensively on 2026-12-11: `rag-quicktunnel.service` registers successfully (journal shows
"Registered tunnel connection", 1 live edge connection, connector healthy), yet every
request to the generated `*.trycloudflare.com` URL returns **HTTP 404 from Cloudflare's
edge** and the connector's log shows zero incoming requests. Tested: user `opc` and `root`,
protocol `quic` and `http2`, multiple fresh registrations — identical result. Named/token
tunnels from the same box work fine (the user's `voltage.`/`files.` hostnames), so this is
specific to the account-less quick-tunnel service. The unit is left installed
(`--protocol http2`, Restart=always) in case Cloudflare-side behaviour changes; its URL
still changes on every restart and is currently useless.

### Stable hostnames — 2-minute dashboard task (user action, REQUIRED for public access)

The `sometunnel.online` tunnel is **remotely-managed** (systemd runs
`cloudflared tunnel run --token ...` on both the VPS and the Pi; there is **no local
config.yml ingress** on the VPS worth editing — all routing lives in the dashboard).
Because there are **two connectors** (VPS + Raspberry Pi), the service URLs must use the
**VPS Tailscale IP**, not `localhost` — otherwise requests landing on the Pi connector
would try to reach the Pi's own localhost and fail.

**Steps (Cloudflare Zero Trust dashboard):**

1. Open https://one.dash.cloudflare.com → pick the account that owns `sometunnel.online`.
2. **Networks → Tunnels** → click the tunnel that serves `sometunnel.online`
   (the one whose connector shows both the VPS and `myapp-pi`).
3. Open the **Public Hostname** tab → **Add a public hostname**:
   - Subdomain `rag`, Domain `sometunnel.online`, Type `HTTP`,
     URL **`100.105.42.65:8020`** → Save.
4. **Add a public hostname** again:
   - Subdomain `streamlit`, Domain `sometunnel.online`, Type `HTTP`,
     URL **`100.105.42.65:8502`** → Save.
5. Done — DNS records + ingress are published automatically (remotely-managed tunnel).
   Verify from any browser: `https://rag.sometunnel.online` (web app) and
   `https://streamlit.sometunnel.online` (graded UI).

6. Once the stable hostnames work, retire the ephemeral quick tunnel:
   `sudo systemctl disable --now rag-quicktunnel`

**Firewall note (already done by the deployer):** the VPS `firewalld` **tailnet zone**
(source 100.64.0.0/10) now allows `8020/tcp` and `8502/tcp`, so either tunnel connector
(VPS or the Raspberry Pi) can reach the services via `100.105.42.65`. Verified working
from another tailnet machine:
`curl http://100.105.42.65:8020/api/health` → 200 JSON.

> Why not edit `/etc/cloudflared/config.yml`? That file belongs to the **separate**
> locally-managed `voltage-lens` tunnel (serving `voltage.` / `files.` hostnames) — touching
> it risks breaking existing services, and DNS for a named tunnel still needs dashboard
> action. The dashboard path above touches nothing existing.

## Configuration & secrets

- `.env` on the VPS is a **template** (`GROQ_API_KEY=` empty); the coordinator/user pastes
  the real key. Providers: `mock` always works offline; `ollama` works once the key-less
  daemon is up; `groq` activates automatically once the key exists.
- Ollama runs on VPS localhost with `hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M` (preferred edge
  model) and `llama3.2:3b`. On this 4-core ARM box under co-tenant load, generation can be
  slow — the API caps LLM calls at 120 s (`API_ANSWER_TIMEOUT`) and the UI shows per-stage
  latency, so slow-but-correct answers degrade gracefully.
- API env knobs: `API_ANSWER_TIMEOUT` (120 s), `API_EVAL_TIMEOUT` (600 s) — set in
  `deploy/rag-api.service`.

## API surface (see /api/config for the live version)

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Instant status: dataset rows, index state, provider availability (groq key present / ollama reachable + models), default provider. |
| `/api/config` | GET | Effective defaults + per-provider model lists + limits. |
| `/api/chat` | POST | `{question, provider?, model?, top_k?, min_similarity?, temperature?}` → grounded answer + sources + latencies. Unavailable **explicitly requested** provider → HTTP 409 JSON; unavailable *default* provider → auto-fallback (ollama→mock) with a `note` field. |
| `/api/compare` | POST | Same body + `providers:[a,b]` → both answers concurrently (per-provider ok/error). |
| `/api/evaluate` | GET | Runs the 16-case battery (cached per provider; `?refresh=true` reruns) → metrics + rows. |
| `/api/upload_dataset` | POST | Multipart CSV/JSON (≤5 MB, ≤2000 rows, requires `id,category,question,answer`) → validated temp dataset + fresh cached index + stats. |

## Local development (Mac)

```bash
# in the shared repo venv (fastapi/uvicorn added additively):
.venv/bin/uvicorn api.main:app --port 8010 --reload
open http://127.0.0.1:8010
```

The frontend is plain static files — no build step. To point the UI at a remote API
(e.g. for a Cloudflare Pages deploy), set `API_BASE` at the top of `webui/app.js`.

---

## UPDATE — Stable public tunnel is LIVE (supersedes the quick-tunnel interim)

A dedicated, locally-managed Cloudflare tunnel **`rag-chatbot`** now serves both apps. The interim quick tunnel was platform-broken (edge 404s) and has been retired on the VPS (`systemctl disable --now rag-quicktunnel`).

- **https://rag.sometunnel.online** → `http://localhost:8020` (FastAPI + modern web UI)
- **https://streamlit.sometunnel.online** → `http://localhost:8502` (Streamlit app)

Assets: `deploy/cloudflared/config.yml` (ingress rules, versioned) and `deploy/cloudflared/cloudflared-rag.service` (systemd unit, installed on the VPS as `cloudflared-rag`). The tunnel credentials JSON lives **only on the VPS** (`deploy/cloudflared/*.json`, gitignored) — never commit it. DNS routes were created with `cloudflared tunnel route dns` using the account origin certificate — no Cloudflare dashboard needed. To rebuild from scratch: `cloudflared tunnel create <name>` → `cloudflared tunnel route dns <name> <hostname>` → copy config + creds to the VPS → `systemctl enable --now cloudflared-rag`.
