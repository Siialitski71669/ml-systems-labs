Backend: fbgemm

| Variant | Accuracy | Size (KB) | Size zlib (KB) | Params | Sparsity | Latency batch-256 (ms) | Latency single (ms) |
|---|---|---|---|---|---|---|---|
| baseline | 0.8986 | 1601.0 | 1485.8 | 409,034 | 0% | 44.31 | 0.481 |
| pruned | 0.9136 | 1601.0 | 591.4 | 409,034 | 70% | 44.82 | 0.461 |
| distilled | 0.8886 | 206.9 | 190.9 | 52,138 | 0% | 22.52 | 0.277 |
| dynamic quant | 0.8994 | 418.8 | 312.8 | 409,034 | 0% | 43.80 | 0.546 |
| static quant | 0.9011 | 413.3 | 375.2 | 409,034 | 0% | 47.20 | 0.547 |
| pruned + static quant | 0.9145 | 413.3 | 172.7 | 409,034 | 70% | 48.62 | 0.550 |
| distilled + static quant | 0.8888 | 60.8 | 49.9 | 52,138 | 0% | 42.46 | 0.531 |
