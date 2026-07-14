#!/usr/bin/env bash

ROOT="${TRUSTLIFT_ROOT:-/home/tahiti/TrustLift}"
PYTHON_BIN="${TRUSTLIFT_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}"
SCRIPT="$ROOT/src/trustlift_pipeline_corrected.py"
LOG_DIR="$ROOT/outputs_corrected/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/run_corrected_${STAMP}.log"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export MKL_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

mkdir -p "$LOG_DIR"
cd "$ROOT" || {
  echo "[FAIL] Cannot enter $ROOT"
  echo "=== Script finished; terminal remains open ==="
}

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[FAIL] Python not found or not executable: $PYTHON_BIN"
  echo "=== Script finished; terminal remains open ==="
elif [ ! -f "$SCRIPT" ]; then
  echo "[FAIL] Corrected pipeline not found: $SCRIPT"
  echo "=== Script finished; terminal remains open ==="
else
  echo "=== TrustLift corrected CPU pipeline ==="
  echo "Root:    $ROOT"
  echo "Python:  $PYTHON_BIN"
  echo "Script:  $SCRIPT"
  echo "Threads: ${TRUSTLIFT_CPU_THREADS:-4}"
  echo "Output:  $ROOT/outputs_corrected"
  echo "Log:     $LOG_FILE"
  echo

  "$PYTHON_BIN" "$SCRIPT" preflight 2>&1 | tee "$LOG_FILE"
  preflight_status=${PIPESTATUS[0]}

  if [ "$preflight_status" -ne 0 ]; then
    echo "[FAIL] Preflight failed; experiments were not started." | tee -a "$LOG_FILE"
  else
    "$PYTHON_BIN" "$SCRIPT" plan 2>&1 | tee -a "$LOG_FILE"
    plan_status=${PIPESTATUS[0]}

    if [ "$plan_status" -ne 0 ]; then
      echo "[FAIL] Run-plan generation failed; experiments were not started." | tee -a "$LOG_FILE"
    else
      "$PYTHON_BIN" "$SCRIPT" run 2>&1 | tee -a "$LOG_FILE"
      run_status=${PIPESTATUS[0]}

      if [ "$run_status" -eq 0 ]; then
        echo "[OK] Corrected experiments finished" | tee -a "$LOG_FILE"
      else
        echo "[FAIL] Corrected experiments stopped with status $run_status" | tee -a "$LOG_FILE"
      fi
    fi
  fi

  echo "=== Script finished; terminal remains open ===" | tee -a "$LOG_FILE"
fi
