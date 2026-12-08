"""Task 2: post-training dynamic quantization - accuracy, size, latency."""
import json
import torch

from common import (RESULTS_DIR, bench_torch, build_baseline, dynamic_quantize, evaluate,
                    load_fashion_mnist, setup, size_kb)


def main() -> None:
    backend = setup()
    print(f"quantization backend: {backend}")
    xtr, ytr, xte, yte = load_fashion_mnist()
    base = build_baseline(xtr, ytr)
    dyn = dynamic_quantize(base)

    out = {"backend": backend, "torch": torch.__version__, "variants": {}}
    for name, m in (("fp32_baseline", base), ("dynamic_int8", dyn)):
        res = {"accuracy": evaluate(m, xte, yte), "size_kb": size_kb(m), **bench_torch(m, xte)}
        out["variants"][name] = res
        print(name, json.dumps(res, indent=2))

    (RESULTS_DIR / "dynamic_quant.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
