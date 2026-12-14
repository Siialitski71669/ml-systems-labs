#!/usr/bin/env bash
# Run from anywhere: bash lab09/src/run_all.sh
# Each timing script runs in its own fresh process (needed for cold-start analysis).
# Before running: close other apps, plug in the laptop, fill in hardware.json.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../results
python versions.py | tee ../results/versions.txt
python prepare_model.py
python env_info.py
python task2_latency.py      | tee ../results/task2_log.txt
python task3_throughput.py   | tee ../results/task3_log.txt
python task4_threads.py      | tee ../results/task4_log.txt
python task5_roofline.py     | tee ../results/task5_log.txt
python task6_energy.py       | tee ../results/task6_log.txt
python task7_runtime.py      | tee ../results/task7_log.txt
