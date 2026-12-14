# Benchmark protocol (written before any measurement)

Commit this file BEFORE running the measurement scripts; the git history is the evidence.

## 1. Question
How fast and how energy-hungry is single-sample inference of the Fashion-MNIST CNN on this machine, how does it scale with batch size and threads, is it compute- or memory-bound, and does ONNX Runtime beat PyTorch beyond run-to-run noise?

## 2. Benchmark components (Reddi Ch. 12.4 checklist)
| Component | Choice |
|---|---|
| Task | 10-class image classification, Fashion-MNIST |
| Workload | Single-sample inference (batch 1), forward pass only, no pre/post-processing, no data loading inside the timed region |
| Model | `SmallCNN`: conv(1→16)-conv(16→32)-fc(1568→256)-fc(256→10), fp32, ~0.42 M parameters, trained 3 epochs with seed 42 |
| Dataset | Fashion-MNIST test set; sample 0 for latency, first *b* samples for batch tests |
| Primary metrics | Latency p50 / p95 / p99 (ms); throughput (samples/s) |
| Secondary metrics | Speedup vs threads; achieved GFLOP/s and GB/s; energy (kWh) and CO2eq (kg) |
| Software | Versions in `versions.txt`; PyTorch eager vs ONNX Runtime CPUExecutionProvider (opset 17) |
| Hardware | Recorded by `env_info.py` into `environment.json`; peak specs in `src/hardware.json` with source |

## 3. Procedure
- Seed 42 for `random`, `numpy`, `torch`, `torch.cuda`.
- Warm-up: **10** calls (timed and stored separately to show cold start), then **100** timed repetitions. Timer: `time.perf_counter_ns`, one call per sample.
- Report percentiles of the 100 samples, never a single run. Throughput = batch / p50 latency.
- Each script runs in a fresh process, so the first calls of Task 2 are genuinely cold.
- Default thread count is 1 for Tasks 2, 3, 6 (training excepted), 7. Task 4 varies it over [1, 2, 4, 8, max logical]. Task 5 uses all threads.
- Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128. Thread counts: 1, 2, 4, 8, max.
- Roofline: matmul n in {128, 256, 512, 1024, 2048}, fp32, FLOP = 2n³; element-wise add with N from 2¹⁶ to 2²⁵ floats, bytes = 3·4·N. Warm-up 3 and 15 repetitions (deviation from 10/100: single ops take hundreds of ms; still ≥ 5 repetitions with a median).
- Runtime comparison: 7 interleaved trials (order alternates), each with the full 10 + 100 protocol, so run-to-run variation can be measured.
- Energy: CodeCarbon in offline mode. Training = 3 epochs. Inference = 20 passes over the 10k test set (a single pass is too short to measure), reported per 1000 samples.

## 4. Controlled conditions
- Close browsers, IDEs, chat and sync apps; nothing else heavy running (`env_info.py` checks idle CPU).
- Laptop plugged in, "best performance" power mode, no battery saver.
- Same machine, same session, same Python environment for all comparisons.
- Let the machine cool down between heavy scripts; no thermal-throttling check beyond watching for drifting latencies.
- No GPU used.

## 5. Decision rules fixed in advance
- "Stops improving" in thread scaling = first thread count whose speedup is < 10 % above the previous count.
- A workload is **memory-bound** if its arithmetic intensity (FLOP/byte) is below the ridge point = peak FLOP/s ÷ peak bandwidth, otherwise **compute-bound**.
- ONNX Runtime vs PyTorch differ "beyond run-to-run variation" only if |difference of median-of-trial-medians| is larger than the range of per-trial medians of both runtimes; a Mann-Whitney U test and a bootstrap CI are reported as supporting evidence.

## 6. Known threats to validity
OS scheduling noise and background services, turbo boost / thermal throttling, small model that fits in cache (not representative of large models), Python overhead dominating batch-1 latency, CodeCarbon power being modelled rather than measured on many machines, one machine only.
