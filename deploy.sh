#!/usr/bin/env bash
set -euo pipefail

REMOTE_DIR="${REMOTE_DIR:-~/gpu-stress-cuda}"
TARGETS=("$@")
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)

if [ "${SSH_BATCH_MODE:-yes}" = "yes" ]; then
  SSH_OPTS+=(-o BatchMode=yes)
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "Usage: $0 user@host [user@host ...]" >&2
  echo "Set REMOTE_DIR to override the remote install path." >&2
  exit 2
fi

for target in "${TARGETS[@]}"; do
  echo "==> Deploying to ${target}:${REMOTE_DIR}"
  COPYFILE_DISABLE=1 LC_ALL=C tar -czf - Makefile README.md gpu_stress.cu run_all_gpus.sh |
    ssh "${SSH_OPTS[@]}" "$target" "mkdir -p ${REMOTE_DIR} && tar -xzf - -C ${REMOTE_DIR} && cd ${REMOTE_DIR} && chmod +x run_all_gpus.sh && export PATH=/usr/local/cuda/bin:/usr/local/cuda-12.4/bin:/usr/local/cuda-12.1/bin:/usr/local/cuda-11.8/bin:/usr/local/cuda-11.7/bin:/usr/local/cuda-11.1/bin:\$PATH && make"
  echo "==> Done: ${target}"
done
