#!/usr/bin/env bash
set -euo pipefail

DURATION="${1:-7200}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [ ! -x ./gpu_stress ]; then
  make
fi

mkdir -p logs
LOG_FILE="logs/gpu_stress_$(date +%Y%m%d_%H%M%S).log"

echo "Logging to ${LOG_FILE}"
nvidia-smi | tee "${LOG_FILE}"
./gpu_stress --seconds "${DURATION}" --gpus all "$@" 2>&1 | tee -a "${LOG_FILE}"
