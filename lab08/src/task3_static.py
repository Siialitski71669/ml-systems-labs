"""Task 3: post-training static quantization, calibrated on 500 random
training images. Extra experiment: a deliberately unrepresentative
calibration set (only class 0) to show why calibration data matters."""
import json

import numpy as np
import torch

from common import (RESULTS_DIR, bench_torch, build_baseline, calibration_indices, evaluate,
                    load_fashion_mnist, setup, size_kb, static_quantize)


def main() -> None:
    backend = setup()
    print(f"quantization backend: {backend}")
    xtr, ytr, xte, yte = load_fashion_mnist()
    base = build_baseline(xtr, ytr)

    idx = calibration_indices(len(xtr), 500)
    class_counts = np.bincount(ytr[idx].numpy(), minlength=10).tolist()
    print("class counts in random calibration subset:", class_counts)

    good = static_quantize(base, xtr[idx], backend)
    biased_idx = (ytr == 0).nonzero().squeeze(1)[:500]  # only T-shirt/top
    biased = static_quantize(base, xtr[biased_idx], backend)

    out = {"backend": backend, "torch": torch.__version__,
           "calibration_class_counts_random": class_counts, "variants": {}}
    for name, m in (("fp32_baseline", base),
                    ("static_int8_random_calib", good),
                    ("static_int8_class0_only_calib", biased)):
        res = {"accuracy": evaluate(m, xte, yte), "size_kb": size_kb(m), **bench_torch(m, xte)}
        out["variants"][name] = res
        print(name, json.dumps(res, indent=2))

    (RESULTS_DIR / "static_quant.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
