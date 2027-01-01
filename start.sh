#!/usr/bin/env bash
set -euo pipefail

# Resolve Python interpreter
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Error: python3 or python not found in PATH." >&2
  exit 1
fi

echo "[DeCrypt] Using Python: $($PYTHON_BIN --version)"

# 1. Install CPU-only PyTorch first so pip does not download CUDA wheels, then install requirements.txt
if $PYTHON_BIN -c 'import sys; raise SystemExit(0 if sys.version_info < (3, 13) else 1)'; then
  TORCH_SPEC="torch>=2.2.0,<=2.4.0"
else
  TORCH_SPEC="torch>=2.4.0"
fi

echo "[DeCrypt] Installing CPU-only PyTorch ($TORCH_SPEC)..."
$PYTHON_BIN -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$TORCH_SPEC"

echo "[DeCrypt] Installing dependencies from requirements.txt..."
$PYTHON_BIN -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# 2. Train model artifacts if any required artifact is missing
REQUIRED_ARTIFACTS=(
  "output/transformer_model.pt"
  "output/transformer_bins.json"
  "output/if_artifacts.joblib"
  "output/risk_scores.csv"
)
MISSING_ARTIFACT=0
for artifact in "${REQUIRED_ARTIFACTS[@]}"; do
  if [ ! -f "$artifact" ]; then
    echo "[DeCrypt] Missing required model artifact: $artifact"
    MISSING_ARTIFACT=1
  fi
done

if [ "$MISSING_ARTIFACT" -eq 1 ]; then
  echo "[DeCrypt] Retraining baseline model artifacts on data/bitcoin_transactions.csv..."
  mkdir -p output
  $PYTHON_BIN -m decrypt.main --data data/bitcoin_transactions.csv --outdir output
else
  echo "[DeCrypt] Found all required model artifacts in output/; skipping training."
fi

# 3. Ensure fail-closed API authentication is configured for this demo session
if [ -z "${DECRYPT_API_KEY:-}" ] && [ -z "${DECRYPT_DEV_MODE:-}" ]; then
  export DECRYPT_API_KEY="$($PYTHON_BIN -c 'import secrets; print("decrypt-demo-" + secrets.token_urlsafe(12))')"
  echo "[DeCrypt] Generated ephemeral demo API key for this session:"
  echo "          DECRYPT_API_KEY=$DECRYPT_API_KEY"
  echo "[DeCrypt] Paste this key into the web UI at http://localhost:8000/ (kept in memory only)."
fi

# 4. Launch Uvicorn on 0.0.0.0:8000
echo "[DeCrypt] Starting Uvicorn on 0.0.0.0:8000..."
exec $PYTHON_BIN -m uvicorn decrypt.service.app:app --host 0.0.0.0 --port 8000
