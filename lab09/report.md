# Lab 9: Benchmarking and acceleration concepts

## 1. Goal

The goal was to benchmark a Fashion-MNIST CNN using a controlled protocol, analyse latency and throughput, investigate CPU thread and batch scaling, classify workloads using a roofline-style model, estimate energy and carbon emissions, and compare PyTorch with ONNX Runtime.

## 2. Method and environment

The experiments used a SmallCNN trained on Fashion-MNIST. Test accuracy was 89.18%.

The benchmark protocol is documented in `results/protocol.md`. It specifies seed 42, 10 warm-up iterations and 100 timed repetitions for latency measurements. Experiments were executed as separate Python processes.

The protocol file was prepared before measurements, but it was not committed to Git before the experiments. Therefore, Git history cannot be used as evidence of its creation time.

Machine:
- CPU: Intel Core i5-12500H (12 physical cores, 16 logical processors; 4 P-cores and 8 E-cores).
- RAM: 15.6 GiB available to the operating system.
- OS: Windows 10, build 26300, 64-bit.
- Python: 3.11.9.
- PyTorch: 2.3.1+cpu.
- Torchvision: 0.18.1+cpu.
- ONNX: 1.16.1.
- ONNX Runtime: 1.18.0.
- CodeCarbon: 2.4.2.
- NumPy: 1.26.4; pandas: 2.2.2; SciPy: 1.13.1; Matplotlib: 3.9.0.

The environment check recorded 5.6% CPU utilization during its idle check. The laptop was plugged in and the battery was at 100%. PyTorch defaulted to 12 CPU threads. The benchmark used CPU execution, not CUDA.

Full environment and package information are stored in `results/environment.json` and `results/versions.txt`.

## 3. Results

### 3.1 Benchmark protocol

The protocol and checklist are available in `results/protocol.md`.

The environment check showed low CPU utilization (5.6%) and confirmed that the laptop was connected to power. Measurements were collected with warm-up iterations before timed repetitions.

Deviation: the protocol was not committed to Git before measurement, so its original timestamp cannot be independently verified through repository history.

### 3.2 Single-sample latency

The single-sample latency experiment used one CPU thread, 10 warm-up calls and 100 measured calls.

| Metric | Result |
|---|---:|
| p50 | 0.23415 ms |
| p95 | 0.33135 ms |
| p99 | 0.38835 ms |
| Mean | 0.24347 ms |
| Standard deviation | 0.04057 ms |
| Minimum | 0.19320 ms |
| Maximum | 0.45280 ms |
| First call | 2.99410 ms |
| First call / p50 | 12.79x |
| Throughput estimated from p50 | 4270.77 samples/s |

![Latency histogram](results/latency_hist.png)

The first call was approximately 12.8 times slower than the median. The subsequent warm-up calls were much faster: after the first call, they ranged approximately from 0.21 to 0.30 ms.

This indicates a noticeable cold-start effect. Possible causes include lazy initialization, memory allocation, cache population and creation of CPU backend primitives. The experiment does not isolate the contribution of each cause. Reporting only the first call would therefore give a misleading picture of steady-state inference latency.

### 3.3 Throughput versus batch size

| Batch | p50 latency (ms) | Throughput (samples/s) |
|---:|---:|---:|
| 1 | 0.50160 | 1993.62 |
| 2 | 0.91655 | 2182.10 |
| 4 | 1.46830 | 2724.24 |
| 8 | 2.77595 | 2881.90 |
| 16 | 3.11485 | 5136.68 |
| 32 | 5.35155 | 5979.58 |
| 64 | 9.39645 | 6811.08 |
| 128 | 19.36630 | 6609.42 |

![Throughput by batch size](results/throughput.png)

Throughput increased with batch size up to 64 samples, reaching approximately 6811 samples/s. At batch size 128, it decreased slightly to approximately 6609 samples/s.

Batching improves throughput because the overhead of an inference call is amortized across more samples and the CPU can process larger operations more efficiently. However, larger batches also increase total latency. The best throughput in this experiment was achieved at batch size 64, not 128.

### 3.4 CPU thread scaling

The experiment measured batch-256 and single-sample inference using 1, 2, 4, 8 and 16 CPU threads.

| Threads | Batch-256 p50 (ms) | Batch speedup | Ideal speedup | Efficiency | Single-sample speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.7210 | 1.00x | 1x | 100.0% | 1.00x |
| 2 | 22.8975 | 1.69x | 2x | 84.6% | 0.92x |
| 4 | 15.7401 | 2.46x | 4x | 61.5% | 0.59x |
| 8 | 14.0260 | 2.76x | 8x | 34.5% | 0.43x |
| 16 | 10.9452 | 3.54x | 16x | 22.1% | 0.51x |

![Thread scaling](results/threads.png)

For batch size 256, increasing the number of threads reduced latency. The best measured result was 10.95 ms with 16 threads, corresponding to a 3.54x speedup over one thread.

The experiment did not detect a plateau under the specified rule of less than 10% improvement over the previous thread count. The improvement from 8 to 16 threads was still approximately 28%.

Scaling was far below ideal linear speedup. At 16 threads, the measured speedup was 3.54x rather than 16x. Possible reasons include synchronization overhead, memory access costs and differences between P-cores and E-cores.

Single-sample inference behaved differently: one thread was fastest. Increasing the thread count made it slower, because a small operation does not provide enough work to compensate for parallelization overhead.

### 3.5 Roofline-style analysis

The roofline reference values were:

- Estimated theoretical FP32 compute peak: 710.4 GFLOP/s.
- Assumed theoretical memory bandwidth: 25.6 GB/s, corresponding to single-channel DDR4-3200.
- Ridge point: 27.75 FLOP/byte.

The compute peak is a derived theoretical estimate based on AVX2/FMA and clock assumptions, not an officially published Intel benchmark result. The memory bandwidth is also a theoretical reference, not a measured DRAM bandwidth.

| Operation | Size | Arithmetic intensity (FLOP/B) | Achieved GFLOP/s | Achieved GB/s | Class |
|---|---:|---:|---:|---:|---|
| Matmul | 128 | 21.33 | 36.28 | 1.70 | Memory-bound |
| Matmul | 256 | 42.67 | 130.51 | 3.06 | Compute-bound |
| Matmul | 512 | 85.33 | 311.92 | 3.66 | Compute-bound |
| Matmul | 1024 | 170.67 | 418.83 | 2.45 | Compute-bound |
| Matmul | 2048 | 341.33 | 443.88 | 1.30 | Compute-bound |
| Add | 2^25 floats | 0.0833 | 1.13 | 13.56 | Memory-bound |

![Roofline results](results/roofline.png)

Matrix multiplication arithmetic intensity increases with matrix size. The 128 × 128 case is below the ridge point and is classified as memory-bound by the model. The larger matrix sizes are above the ridge point and are classified as compute-bound.

Element-wise addition has very low arithmetic intensity: 1/12 FLOP per byte. It is therefore memory-bound for all tested sizes.

Small addition arrays produced apparent bandwidth above the theoretical DRAM bandwidth because they can be served partly from CPU caches. For the largest array, the measured bandwidth was approximately 13.56 GB/s, below the assumed 25.6 GB/s reference.

These classifications are based on the theoretical roofline reference and arithmetic intensity. They are useful approximations, not proof that every operation is limited by only one hardware resource.

### 3.6 Energy and carbon estimates

CodeCarbon was used in offline tracking mode.

| Run | Duration (s) | Energy (kWh) | CO2 equivalent (kg) |
|---|---:|---:|---:|
| Training, 3 epochs | 27.61 | 0.00039789 | 0.00025195 |
| Inference, 20 passes over 10,000 samples | 9.06 | 0.00013236 | 0.00008382 |
| Inference per 1,000 samples | — | 0.0000006618 | 0.0000004191 |

The inference experiment processed 200,000 samples in total.

Training for three epochs consumed approximately 60.1 times as much energy as one inference pass over 10,000 samples. Compared with the complete 20-pass inference experiment, training consumed approximately 3.0 times as much energy.

This illustrates why training and inference should be considered separately. Training can be relatively expensive, but inference is repeated many times after deployment. At millions of predictions, cumulative inference energy and emissions can become significant.

These values are estimates, not direct measurements from a wall power meter. CodeCarbon used estimated CPU and RAM power values. Background machine activity can affect machine-level attribution, and the estimated power model may differ from actual consumption. The carbon estimate also depends on the selected country-level emission factor. Short experiments are especially sensitive to sampling resolution. The values should therefore be treated as approximate order-of-magnitude estimates, not precise measurements.

### 3.7 PyTorch versus ONNX Runtime

Both runtimes were tested on CPU with one thread, using one input sample, 10 warm-up iterations, 100 timed repetitions and 7 trials.

| Runtime | Median of trial medians (ms) | Trial-median range (ms) | CV (%) | Pooled p95 (ms) |
|---|---:|---:|---:|---:|
| PyTorch | 0.20290 | 0.41355 | 51.34 | 0.83203 |
| ONNX Runtime | 0.06150 | 0.02570 | 13.75 | 0.20625 |

Difference (PyTorch minus ONNX Runtime): 0.1414 ms.

Median speed ratio: PyTorch was approximately 3.30 times slower.

Bootstrap 95% confidence interval for the difference: [0.1243, 0.2950] ms.

Mann-Whitney U test p-value: 0.000583.

Maximum absolute difference between model outputs: 0.00000191.

![Runtime comparison](results/runtime_compare.png)

The median measurements indicate that ONNX Runtime was substantially faster. The maximum output difference was very small, suggesting that both runtimes produced nearly identical numerical outputs.

The statistical test and bootstrap confidence interval indicate a difference between the observed trial measurements. However, the PyTorch results had substantial run-to-run variation, including unusually slow trials. The median difference of 0.1414 ms was smaller than the full PyTorch trial-median range of 0.41355 ms. Therefore, under the conservative range-based rule, the difference does not exceed the full observed run-to-run variation.

The results suggest a real performance advantage for ONNX Runtime in this experiment, but the high PyTorch variability means the exact speed ratio should be interpreted cautiously. This conclusion applies only to single-sample CPU inference on this machine.

## 4. Three conclusions

1. Latency should be reported using percentiles and repeated measurements, not only one timing. The first call took approximately 2.99 ms, while the steady-state median was 0.234 ms. Cold-start behaviour can therefore substantially distort a single measurement.

2. Batch size and workload size affect performance. Throughput was highest at batch size 64. More CPU threads improved large-batch inference, but scaling was far from linear and single-sample inference was fastest with one thread. The roofline experiment classified larger matrix multiplications as compute-bound and element-wise addition as memory-bound.

3. ONNX Runtime achieved a substantially lower median latency than PyTorch, with nearly identical outputs. However, PyTorch showed high run-to-run variation, so the exact speedup is uncertain. CodeCarbon provided useful approximate energy and carbon estimates, but these should not be treated as direct power measurements.
