#!/usr/bin/env bash

ROOT="${TRUSTLIFT_ROOT:-/home/tahiti/TrustLift}"
PYTHON_BIN="${TRUSTLIFT_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}"

export TRUSTLIFT_ROOT="$ROOT"
export TRUSTLIFT_PYTHON="$PYTHON_BIN"
export TRUSTLIFT_CLIP="${TRUSTLIFT_CLIP:-/home/tahiti/Forensics/models/clip_vit_base_patch32}"
export TRUSTLIFT_CPU_THREADS="${TRUSTLIFT_CPU_THREADS:-4}"
export TRUSTLIFT_BATCH_SIZE="${TRUSTLIFT_BATCH_SIZE:-8}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$TRUSTLIFT_CPU_THREADS"
export MKL_NUM_THREADS="$TRUSTLIFT_CPU_THREADS"
export OPENBLAS_NUM_THREADS="$TRUSTLIFT_CPU_THREADS"
export NUMEXPR_NUM_THREADS="$TRUSTLIFT_CPU_THREADS"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

if [ -d "$ROOT" ]; then
  cd "$ROOT"
  mkdir -p outputs/logs
  LOG_FILE="outputs/logs/run_cpu_$(date +%Y%m%d_%H%M%S).log"

  run_logged() {
    "$@" 2>&1 | tee -a "$LOG_FILE"
    return "${PIPESTATUS[0]}"
  }

  echo "=== TrustLift CPU run ===" | tee "$LOG_FILE"
  echo "Root: $ROOT" | tee -a "$LOG_FILE"
  echo "Python: $PYTHON_BIN" | tee -a "$LOG_FILE"
  echo "CLIP: $TRUSTLIFT_CLIP" | tee -a "$LOG_FILE"
  echo "Threads: $TRUSTLIFT_CPU_THREADS" | tee -a "$LOG_FILE"
  echo "Log: $ROOT/$LOG_FILE" | tee -a "$LOG_FILE"

  if run_logged "$PYTHON_BIN" -u src/trustlift_pipeline.py preflight; then
    echo "[OK] Preflight finished" | tee -a "$LOG_FILE"

    if run_logged "$PYTHON_BIN" -u src/trustlift_pipeline.py plan; then
      echo "[OK] 181-run plan created" | tee -a "$LOG_FILE"

      if run_logged "$PYTHON_BIN" -u src/trustlift_pipeline.py extract; then
        echo "[OK] Feature cache ready" | tee -a "$LOG_FILE"

        if run_logged "$PYTHON_BIN" -u src/trustlift_pipeline.py run; then
          echo "[OK] Experiments finished" | tee -a "$LOG_FILE"
        else
          echo "[FAIL] Experiment stage failed; terminal remains open." | tee -a "$LOG_FILE"
        fi
      else
        echo "[FAIL] Feature extraction failed; experiments were not started." | tee -a "$LOG_FILE"
      fi
    else
      echo "[FAIL] Could not build the run plan." | tee -a "$LOG_FILE"
    fi
  else
    echo "[FAIL] Preflight failed; no experiment was started." | tee -a "$LOG_FILE"
  fi

  echo "=== Script finished; terminal remains open ===" | tee -a "$LOG_FILE"
else
  echo "[FAIL] Project directory not found: $ROOT"
  echo "Terminal remains open."
fi
