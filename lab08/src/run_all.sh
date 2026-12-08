#!/usr/bin/env bash
# Run all Lab 8 experiments from the repo root: bash lab08/src/run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../results
python versions.py | tee ../results/versions.txt
python task1_manual_quant.py | tee ../results/task1_log.txt
python task2_dynamic.py      | tee ../results/task2_log.txt
python task3_static.py       | tee ../results/task3_log.txt
python task4_onnx.py         | tee ../results/task4_log.txt
python task5_compare.py      | tee ../results/task5_log.txt
