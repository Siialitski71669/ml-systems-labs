"""Task 7: PyTorch vs ONNX Runtime, same protocol (single sample, 1 thread,
10 warm-up, 100 reps), repeated in 7 interleaved trials so that run-to-run
variation can be estimated and compared with the difference."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from scipy.stats import mannwhitneyu

from common import (ONNX_PATH, RESULTS_DIR, load_baseline, load_data, measure, pctl, setup)

TRIALS = 7


def main() -> None:
    setup()
    torch.set_num_threads(1)
    model = load_baseline()
    xte, _ = load_data(False)
    x1 = xte[:1]
    x1_np = x1.numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=so, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        ref = model(x1).numpy()
    got = sess.run(None, {"input": x1_np})[0]
    print("max abs output diff:", float(np.abs(ref - got).max()))

    runners = {
        "pytorch": lambda: model(x1),
        "onnxruntime": lambda: sess.run(None, {"input": x1_np}),
    }
    samples = {k: [] for k in runners}
    medians = {k: [] for k in runners}
    with torch.no_grad():
        for trial in range(TRIALS):
            order = list(runners) if trial % 2 == 0 else list(runners)[::-1]  # interleave
            for name in order:
                _, t = measure(runners[name])
                samples[name].append(t)
                medians[name].append(pctl(t)["p50"])
            print(f"trial {trial}: " + ", ".join(f"{k}={medians[k][-1]:.4f} ms" for k in runners))

    mt, mo = np.array(medians["pytorch"]), np.array(medians["onnxruntime"])
    diff = float(np.median(mt) - np.median(mo))
    rng_t, rng_o = float(mt.max() - mt.min()), float(mo.max() - mo.min())
    stat = mannwhitneyu(mt, mo, alternative="two-sided")
    rs = np.random.RandomState(42)
    boots = [np.median(rs.choice(mt, TRIALS)) - np.median(rs.choice(mo, TRIALS)) for _ in range(10000)]
    ci = np.percentile(boots, [2.5, 97.5])
    exceeds = abs(diff) > max(rng_t, rng_o)
    res = {
        "trials": TRIALS,
        "median_of_trial_medians_ms": {"pytorch": float(np.median(mt)), "onnxruntime": float(np.median(mo))},
        "trial_medians_ms": {"pytorch": mt.tolist(), "onnxruntime": mo.tolist()},
        "run_to_run_range_ms": {"pytorch": rng_t, "onnxruntime": rng_o},
        "run_to_run_cv_percent": {"pytorch": float(100 * mt.std() / mt.mean()),
                                  "onnxruntime": float(100 * mo.std() / mo.mean())},
        "difference_pytorch_minus_ort_ms": diff,
        "speed_ratio_pytorch_over_ort": float(np.median(mt) / np.median(mo)),
        "bootstrap_95ci_diff_ms": ci.tolist(),
        "mannwhitney_p": float(stat.pvalue),
        "difference_exceeds_run_to_run_variation": bool(exceeds),
        "pooled_p95_ms": {k: pctl(np.concatenate(v))["p95"] for k, v in samples.items()},
        "pooled_p99_ms": {k: pctl(np.concatenate(v))["p99"] for k, v in samples.items()},
    }
    print(json.dumps(res, indent=2))
    (RESULTS_DIR / "runtime_compare.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, (k, m) in enumerate(medians.items()):
        ax[0].scatter([i] * TRIALS, m, alpha=0.8)
        ax[0].hlines(np.median(m), i - 0.2, i + 0.2, color="k")
    ax[0].set_xticks([0, 1], list(medians))
    ax[0].set_ylabel("trial p50 latency (ms)")
    ax[0].set_title(f"Per-trial medians ({TRIALS} trials)")
    ax[1].boxplot([np.concatenate(samples[k]) for k in runners], labels=list(runners), showfliers=True)
    ax[1].set_ylabel("latency (ms), all samples")
    ax[1].set_yscale("log")
    ax[1].set_title("Pooled single-sample latencies")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "runtime_compare.png", dpi=150)


if __name__ == "__main__":
    main()
