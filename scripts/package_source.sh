#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_FILE="${OUT_DIR}/distributed-gpt2-ddp-pp_${TIMESTAMP}.zip"

mkdir -p "${OUT_DIR}"
mkdir -p "${ROOT_DIR}/submit_figures"

cd "${ROOT_DIR}"
zip -r "${OUT_FILE}" \
  README.md \
  requirements.txt \
  pytest.ini \
  data_parallel \
  pipeline \
  project \
  tests \
  scripts \
  submit_figures \
  -x "*/__pycache__/*" \
     "*.pyc" \
     "tests/model*_gradients.pth" \
     ".git/*" \
     ".venv/*" \
     ".pytest_cache/*" \
     "workdir/*" \
     "dist/*"

echo "Created archive: ${OUT_FILE}"
