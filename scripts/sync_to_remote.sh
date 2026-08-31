#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/sync_to_remote.sh <user@host> <remote_dir> [--with-acne04-tar]

Examples:
  scripts/sync_to_remote.sh root@1.2.3.4 /workspace/skin-ai-agent-thesis
  scripts/sync_to_remote.sh ubuntu@1.2.3.4 /home/ubuntu/skin-ai-agent-thesis --with-acne04-tar

Environment variables:
  SSH_PORT      Optional SSH port, default: 22
  SSH_KEY       Optional SSH private key path

Notes:
  - Code is synced with rsync.
  - Large generated folders are excluded by default.
  - If --with-acne04-tar is provided, only data/raw/acne04/Classification.tar is uploaded.
EOF
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

REMOTE_HOST="$1"
REMOTE_DIR="$2"
WITH_ACNE04_TAR="${3:-}"
SSH_PORT="${SSH_PORT:-22}"
SSH_KEY="${SSH_KEY:-}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACNE04_TAR="${PROJECT_ROOT}/data/raw/acne04/Classification.tar"

SSH_ARGS=(-p "${SSH_PORT}")
if [[ -n "${SSH_KEY}" ]]; then
  SSH_ARGS+=(-i "${SSH_KEY}")
fi

RSYNC_RSH="ssh ${SSH_ARGS[*]}"

echo "Project root: ${PROJECT_ROOT}"
echo "Remote: ${REMOTE_HOST}:${REMOTE_DIR}"

ssh "${SSH_ARGS[@]}" "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}' '${REMOTE_DIR}/data/raw/acne04'"

rsync -avz --delete \
  -e "${RSYNC_RSH}" \
  --exclude ".git/" \
  --exclude ".venv/" \
  --exclude "venv/" \
  --exclude "__pycache__/" \
  --exclude ".pytest_cache/" \
  --exclude ".ruff_cache/" \
  --exclude ".DS_Store" \
  --exclude "data/raw/" \
  --exclude "data/processed/" \
  --exclude "data/memory/" \
  --exclude "models/" \
  --exclude "reports/figures/" \
  "${PROJECT_ROOT}/" \
  "${REMOTE_HOST}:${REMOTE_DIR}/"

if [[ "${WITH_ACNE04_TAR}" == "--with-acne04-tar" ]]; then
  if [[ ! -f "${ACNE04_TAR}" ]]; then
    echo "ACNE04 tar not found: ${ACNE04_TAR}" >&2
    exit 1
  fi
  rsync -avz -e "${RSYNC_RSH}" "${ACNE04_TAR}" "${REMOTE_HOST}:${REMOTE_DIR}/data/raw/acne04/"
fi

cat <<EOF

Sync complete.

Next commands on the remote server:
  cd ${REMOTE_DIR}
  python -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -e .

If you uploaded Classification.tar:
  mkdir -p data/raw/acne04/classification
  tar -xf data/raw/acne04/Classification.tar -C data/raw/acne04/classification
  python scripts/prepare_acne04_imagefolder.py

Train EfficientNet-B0:
  python scripts/train_acne_classifier.py --architecture efficientnet_b0 --epochs 10 --batch-size 32

Train ResNet50:
  python scripts/train_acne_classifier.py --architecture resnet50 --epochs 10 --batch-size 32 --lr 1e-4
EOF
