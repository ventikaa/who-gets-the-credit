#!/usr/bin/env bash
# Re-run the whole analysis from the raw data. Usage: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/src"
PY="${PYTHON:-python3}"
for s in 01_gather_clean 02_missing_gender_audit 03_trends 04_compare_datasets 05_bechdel_models 06_robust_inference; do
  echo "=== $s ==="; "$PY" "$s.py" > "../outputs/log_$s.txt" 2>&1 && echo ok
done
