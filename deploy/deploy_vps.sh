#!/usr/bin/env bash
# =============================================================================
# deploy_vps.sh — rsync + provision the RAG chatbot to the Oracle VPS.
# Run from the Mac, from the repo root:
#   bash deploy/deploy_vps.sh
#
# Target: opc@100.105.42.65 (Tailscale IP; ALWAYS use this, never `ssh vps` —
# that hostname load-balances across the VPS and a Raspberry Pi).
#
# Ports on the VPS: API=8020, Streamlit=8502 (8000/8501 are occupied by other
# services on this box). Services bind 0.0.0.0 so the Cloudflare tunnel can
# reach them via the Tailscale IP from either tunnel connector.
# =============================================================================
set -euo pipefail

HOST="opc@100.105.42.65"
KEY="$HOME/.ssh/oracle-vps.key"
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes)
REMOTE_DIR="rag-dataset-chatbot"
API_PORT=8020
STREAMLIT_PORT=8502

SSH_CMD=(ssh "${SSH_OPTS[@]}" "$HOST")

echo "==> [1/5] rsync project -> $HOST:~/$REMOTE_DIR (excluding venv/index/secrets)"
rsync -az --delete \
  -e "ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes" \
  --exclude ".venv" \
  --exclude ".git" \
  --exclude "chroma_db" \
  --exclude "chroma_db_api" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude ".env" \
  --exclude ".DS_Store" \
  --exclude "screenshots" \
  --exclude "api/uploads" \
  --exclude "evaluation/TEST_REPORT.md" \
  ./ "$HOST:$REMOTE_DIR/"

echo "==> [2/5] remote provision: uv + venv (Python 3.12) + deps + index"
"${SSH_CMD[@]}" bash -s <<REMOTE
set -euo pipefail
cd ~/$REMOTE_DIR
UV="\$HOME/.local/bin/uv"

# --- uv (absolute path everywhere: non-interactive shells have no ~/.local/bin) ---
if [ ! -x "\$UV" ]; then
  echo "  installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
"\$UV" --version

# --- venv (create once; refresh packages every deploy) ---
if [ ! -x .venv/bin/python ]; then
  echo "  creating .venv with Python 3.12..."
  "\$UV" venv --python 3.12 .venv
fi
echo "  installing python dependencies..."
"\$UV" pip install --python .venv/bin/python -r requirements.txt
if [ -f api/requirements-api.txt ]; then
  "\$UV" pip install --python .venv/bin/python -r api/requirements-api.txt
fi

# --- .env TEMPLATE (only if missing; NEVER overwrite the real one) ---
if [ ! -f .env ]; then
  cat > .env <<'ENVTEMPLATE'
# Template — paste the real GROQ_API_KEY here (never commit this file).
GROQ_API_KEY=
LLM_PROVIDER=mock
LLM_MODEL=
OLLAMA_BASE_URL=http://localhost:11434
ENVTEMPLATE
  echo "  wrote .env template (no secrets inside)"
fi

# --- vector index (downloads the embedding model on first run) ---
if [ -f scripts/build_index.py ]; then
  echo "  building vector index..."
  .venv/bin/python scripts/build_index.py
fi
REMOTE

echo "==> [3/5] install systemd units + (re)start services"
"${SSH_CMD[@]}" bash -s <<REMOTE
set -euo pipefail
cd ~/$REMOTE_DIR
for unit in rag-api.service rag-streamlit.service rag-quicktunnel.service; do
  sudo cp -f deploy/\$unit /etc/systemd/system/\$unit
done
sudo systemctl daemon-reload
sudo systemctl enable --now rag-api.service rag-streamlit.service rag-quicktunnel.service >/dev/null 2>&1 || true
sudo systemctl restart rag-api.service rag-streamlit.service rag-quicktunnel.service
sleep 4
systemctl is-active rag-api rag-streamlit rag-quicktunnel || true
REMOTE

echo "==> [4/5] health check (remote localhost:$API_PORT)"
for i in 1 2 3 4 5 6; do
  if "${SSH_CMD[@]}" "curl -sf --max-time 5 http://127.0.0.1:$API_PORT/api/health >/dev/null 2>&1"; then
    "${SSH_CMD[@]}" "curl -s --max-time 5 http://127.0.0.1:$API_PORT/api/health" | head -c 600
    echo; break
  fi
  echo "  waiting for API..."; sleep 5
done

echo "==> [5/5] quick-tunnel public URL (changes on service restart!)"
"${SSH_CMD[@]}" "journalctl -u rag-quicktunnel -n 200 --no-pager 2>/dev/null | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1" \
  || echo "  (URL not found yet — run: journalctl -u rag-quicktunnel -n 100)"

echo "==> Streamlit check: curl -s http://127.0.0.1:$STREAMLIT_PORT (expect HTML with 'Streamlit')"
echo "Done."
