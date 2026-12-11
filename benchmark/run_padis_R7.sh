#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GPU=${1:-0}
MODE=${2:-check}
shift "$(( $# >= 2 ? 2 : $# ))"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
exec python -u "$HERE/eval_padis.py" --mode "$MODE" "$@"
