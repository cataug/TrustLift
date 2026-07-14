#!/usr/bin/env bash

ROOT="${TRUSTLIFT_ROOT:-/home/tahiti/TrustLift}"
PYTHON_BIN="${TRUSTLIFT_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}"
SCRIPT="$ROOT/src/trustlift_v2.py"
COMMAND="${1:-all}"

export TRUSTLIFT_ROOT="$ROOT"
export TRUSTLIFT_PYTHON="$PYTHON_BIN"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export MKL_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

mkdir -p "$ROOT/outputs_v2/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$ROOT/outputs_v2/logs/v2_${COMMAND}_${STAMP}.log"

echo "=== TrustLift V2 CPU run ==="
echo "Root:      $ROOT"
echo "Python:    $PYTHON_BIN"
echo "Command:   $COMMAND"
echo "Threads:   ${TRUSTLIFT_CPU_THREADS:-4}"
echo "CF base:   ${TRUSTLIFT_V2_BASE_CONFIG:-auto}"
echo "Log:       $LOG"
echo

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[FAIL] Python is not executable: $PYTHON_BIN"
elif [ ! -f "$SCRIPT" ]; then
  echo "[FAIL] V2 script is missing: $SCRIPT"
else
  "$PYTHON_BIN" "$SCRIPT" "$COMMAND" > >(tee "$LOG") 2>&1
  STATUS=$?
  echo
  if [ "$STATUS" -eq 0 ]; then
    echo "[OK] TrustLift V2 command finished"
  else
    echo "[FAIL] TrustLift V2 returned status $STATUS"
    echo "See: $LOG"
  fi
fi

echo "=== Script finished; terminal remains open ==="
