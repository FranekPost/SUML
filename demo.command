#!/bin/bash
# Double-click on macOS, or run ./demo.command in a terminal.
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [ ! -x .venv/bin/python ]; then
    uv venv --python 3.11 .venv
fi
uv pip install --python .venv/bin/python -r requirements-dev.txt
export PATH="$PWD/.venv/bin:$PATH"
server=""
app=""
cleanup() {
    if [ -n "$app" ]; then kill "$app" 2>/dev/null || true; fi
    if [ -n "$server" ]; then kill "$server" 2>/dev/null || true; fi
}
trap cleanup EXIT
wait_ready() {
    for attempt in {1..60}; do
        if curl -fsS "$1" >/dev/null 2>&1; then return; fi
        kill -0 "$2" 2>/dev/null || return 1
        sleep 1
    done
    echo "Timed out waiting for $1" >&2
    return 1
}
if ! curl -fsS http://127.0.0.1:5000/health >/dev/null 2>&1; then
    mlflow server --host localhost --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1 &
    server=$!
    wait_ready http://127.0.0.1:5000/health "$server"
fi
if [ ! -f app/model_meta.json ] || [ ! -f app/model.joblib ] || [ ! -d mlartifacts ]; then
    python train_model.py
fi
if ! curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1; then
    streamlit run app/app.py --server.address 127.0.0.1 --server.headless true &
    app=$!
    wait_ready http://127.0.0.1:8501/_stcore/health "$app"
fi
echo "MLflow: http://localhost:5000   Streamlit: http://127.0.0.1:8501"
if [ "$(uname)" = Darwin ]; then
    open http://localhost:5000 http://127.0.0.1:8501
fi
wait
