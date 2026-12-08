"""Task 4: export to ONNX, verify numerical agreement (< 1e-4), measure
ONNX Runtime latency versus PyTorch."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (RESULTS_DIR, bench_torch, build_baseline, load_fashion_mnist, median_ms,
                    setup)

TOL = 1e-4


def main() -> None:
    setup()
    xtr, ytr, xte, yte = load_fashion_mnist()
    model = build_baseline(xtr, ytr).eval()

    path = RESULTS_DIR / "baseline.onnx"
    torch.onnx.export(
        model, torch.zeros(1, 1, 28, 28), str(path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    onnx.checker.check_model(onnx.load(str(path)))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    x = xte[:1000]
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    max_abs = float(np.abs(ref - got).max())
    argmax_agree = float((ref.argmax(1) == got.argmax(1)).mean())
    print(f"max |torch - onnx| = {max_abs:.3e}  (tolerance {TOL}) -> "
          f"{'PASS' if max_abs < TOL else 'FAIL'}; argmax agreement {argmax_agree:.4f}")

    xb, x1 = xte[:256].numpy(), xte[:1].numpy()
    ort_batch = median_ms(lambda: sess.run(None, {"input": xb}), repeats=7)
    ort_single = median_ms(lambda: sess.run(None, {"input": x1}), repeats=100)
    torch_lat = bench_torch(model, xte)

    out = {
        "onnxruntime": ort.__version__, "onnx": onnx.__version__, "opset": 17,
        "max_abs_diff": max_abs, "tolerance": TOL, "passed": max_abs < TOL,
        "argmax_agreement": argmax_agree, "onnx_size_kb": path.stat().st_size / 1024,
        "latency_ms": {
            "torch_batch256": torch_lat["batch256_ms"], "onnxruntime_batch256": ort_batch,
            "torch_single": torch_lat["single_ms"], "onnxruntime_single": ort_single,
        },
    }
    print(json.dumps(out, indent=2))
    (RESULTS_DIR / "onnx.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
