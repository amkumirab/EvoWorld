#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "Error: Python virtualenv not found at $ROOT/.venv/bin/python" >&2
  echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt" >&2
  exit 1
fi
if [ ! -d "frontend/node_modules" ]; then
  echo "Error: Frontend dependencies missing. Run: (cd frontend && npm ci)" >&2
  exit 1
fi

echo "Starting EvoWorld Backend on http://127.0.0.1:8000 ..."
.venv/bin/python -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

echo "Starting EvoWorld Frontend on http://127.0.0.1:5173 ..."
(cd frontend && npm run dev -- --host 127.0.0.1 --port 5173) &
FRONTEND_PID=$!

trap 'kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true' EXIT INT TERM
wait "$BACKEND_PID" "$FRONTEND_PID"
