# Lab 8: Quantization and Export

## 1. Goal

The goal is to study numerical precision reduction, PyTorch post-training quantization, ONNX export and deployment trade-offs between model accuracy, size and inference latency.

**Setup:** Fashion-MNIST, SmallCNN (16/32 convolution channels, 256 hidden units), CPU inference, 1 thread, seed 42. Quantization backend: **fbgemm**. Library versions are listed in `results/versions.txt`.

Timings are median measurements: 7 runs for batch size 256 and 100 runs for a single image, after warm-up.

## 2. Methods

1. **Manual quantization:** Symmetric quantization with zero-point 0 and scale `max(abs(W)) / qmax`. Tested 8-bit, 4-bit and 2-bit quantization with per-tensor and per-channel scaling on `fc1.weight` (256 x 1568). Measured MSE, SQNR and test accuracy after fake-quantizing all convolutional and linear weights.
2. **Dynamic quantization:** PyTorch `quantize_dynamic` applied to Linear layers. Weights are stored as int8; activations are quantized dynamically during inference. Convolutional layers remain FP32.
3. **Static quantization:** Conv+ReLU and Linear+ReLU layers were fused. Observers were calibrated using 500 training images. A second experiment used 500 images from class 0 only.
4. **ONNX export:** Exported the baseline model with opset 17 and a dynamic batch axis. Checked the ONNX graph and compared ONNX Runtime predictions against PyTorch.
5. **Model variants:** Compared baseline, 70% global L1 unstructured pruning with two fine-tuning epochs, a smaller distilled student (8/16 channels, 64 hidden units), dynamic quantization, static quantization and combinations of pruning/distillation with static quantization. Distillation used temperature 4, alpha 0.7 and five epochs.

## 3. Results

### 3.1 Manual quantization

Baseline FP32 accuracy: **89.86%**.

| Bits | Granularity | MSE | SQNR (dB) | Test accuracy |
|---:|---|---:|---:|---:|
| 8 | Per-tensor | 7.222e-07 | 33.07 | 89.90% |
| 8 | Per-channel | 1.712e-07 | 39.32 | 89.85% |
| 4 | Per-tensor | 2.331e-04 | 7.98 | 89.17% |
| 4 | Per-channel | 5.633e-05 | 14.15 | 89.52% |
| 2 | Per-tensor | 1.439e-03 | 0.08 | 18.16% |
| 2 | Per-channel | 1.189e-03 | 0.90 | 28.66% |

Per-channel quantization reduced reconstruction error at every tested bit width. The difference became especially important at 4 and 2 bits, where individual output channels have different weight ranges. Reducing precision to 2 bits caused a substantial accuracy drop.

![Manual quantization MSE](results/manual_quant_mse.png)

### 3.2 Dynamic quantization

Backend: **fbgemm**.

| Model | Accuracy | Size (KB) | Batch 256 (ms) | Single (ms) |
|---|---:|---:|---:|---:|
| FP32 baseline | 89.86% | 1600.95 | 42.65 | 0.459 |
| Dynamic INT8 | 89.94% | 418.81 | 41.79 | 0.533 |

Dynamic quantization reduced model size by approximately 74% while maintaining accuracy. Batch latency was slightly lower, but single-image latency was higher in this measurement.

### 3.3 Static quantization

Backend: **fbgemm**.

| Model | Accuracy | Size (KB) | Batch 256 (ms) | Single (ms) |
|---|---:|---:|---:|---:|
| FP32 baseline | 89.86% | 1600.95 | 44.67 | 0.481 |
| Static INT8, 500 random images | 90.11% | 413.27 | 49.72 | 0.561 |
| Static INT8, class 0 only | 90.13% | 413.27 | 53.01 | 0.561 |

The random calibration subset contained examples from all ten classes (class counts are recorded in `task3_log.txt`). Representative calibration data is important because observers estimate activation ranges before inference. If deployment activations fall outside those ranges, values may be clipped; overly wide ranges also reduce effective quantization resolution.

In this particular experiment, class-0-only calibration did not reduce measured accuracy: it achieved 90.13%, compared with 90.11% for random calibration. This small difference should not be interpreted as evidence that biased calibration is generally preferable. Calibration quality should be assessed on representative validation data.

### 3.4 ONNX export and validation

| Check | Result |
|---|---:|
| ONNX opset | 17 |
| Maximum absolute difference | 3.815e-06 |
| Allowed tolerance | 1e-04 |
| Validation | PASS |
| Argmax agreement | 100% |
| ONNX file size | 2.75 KB |
| External ONNX weights file | 1597.56 KB |

The maximum absolute difference is below the specified tolerance, so the exported model passes numerical validation.

| Runtime | Batch 256 (ms) | Single (ms) |
|---|---:|---:|
| PyTorch FP32 | 42.66 | 0.476 |
| ONNX Runtime CPU | 8.46 | 0.124 |

ONNX Runtime was faster in this benchmark: approximately 5.0x for batch inference and 3.8x for single-image inference. The ONNX graph uses an external weights file, so both `baseline.onnx` and `baseline.onnx.data` must be kept together.

### 3.5 Model variant comparison

| Variant | Accuracy | Size (KB) | zlib (KB) | Params | Sparsity | Batch 256 (ms) | Single (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 89.86% | 1600.95 | 1485.76 | 409034 | 0% | 44.31 | 0.481 |
| Pruned | 91.36% | 1601.01 | 591.44 | 409034 | 70% | 44.82 | 0.461 |
| Distilled | 88.86% | 206.89 | 190.92 | 52138 | 0% | 22.52 | 0.277 |
| Dynamic quant | 89.94% | 418.81 | 312.81 | 409034 | 0% | 43.80 | 0.546 |
| Static quant | 90.11% | 413.27 | 375.19 | 409034 | 0% | 47.20 | 0.547 |
| Pruned + static quant | **91.45%** | 413.27 | 172.68 | 409034 | 70% | 48.62 | 0.550 |
| Distilled + static quant | 88.88% | **60.77** | **49.87** | 52138 | 0% | 42.46 | 0.531 |

![Model variant comparison](results/variants_plot.png)

Unstructured pruning sets individual weights to zero but preserves dense tensor dimensions. Therefore, the ordinary model size and dense-kernel latency do not necessarily decrease. The compressed size demonstrates the benefit of storing repeated zero values efficiently; actual speed improvements require sparse-aware kernels or structured pruning.

**Deployment recommendations**

| Target | Recommended variant | Reason |
|---|---|---|
| Cloud | Pruned + static quant | Highest measured accuracy (91.45%) and substantially smaller compressed representation. |
| Edge | Distilled FP32 | Low single-image latency (0.277 ms) and much smaller size than the baseline. |
| Mobile | Distilled + static quant | Smallest tested model (60.77 KB), with 88.88% accuracy. Must be benchmarked on the target ARM device/backend. |
| TinyML | Distilled + static quant (candidate) | Smallest tested weight file. Actual RAM, activation memory and device compatibility still need validation. |

These deployment choices are based on the measurements in this experiment. The mobile and TinyML recommendations are candidates, not hardware-validated deployments.

## 4. Conclusions

1. Manual quantization showed that lower bit widths increase reconstruction error. Per-channel scaling consistently reduced MSE compared with per-tensor scaling, especially at 4 and 2 bits.
2. Dynamic and static INT8 quantization reduced model size from approximately 1601 KB to 419 KB and 413 KB, respectively, while maintaining or slightly improving measured accuracy. Calibration data should represent the expected input distribution, even though the class-0 control did not reduce accuracy in this particular run.
3. ONNX export passed validation: maximum absolute difference was 3.815e-06, below the 1e-04 tolerance, with 100% argmax agreement. The best measured accuracy came from pruned + static quantization (91.45%); the smallest model was distilled + static quantization (60.77 KB).

## 5. Individual project milestone

The separate individual project milestone from Lab 4 (data pipeline, trained baseline model and `metrics.json`) is **not included in this Lab 8 results package yet**. It has been deferred and must be completed separately.
