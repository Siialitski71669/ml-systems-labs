"""Task 2: single-sample latency percentiles, histogram, cold-start effect.
Run in a FRESH process so the first calls really are cold."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import REPS, RESULTS_DIR, WARMUP, load_baseline, load_data, measure, pctl, setup


def main() -> None:
    setup()
    torch.set_num_threads(1)
    model = load_baseline()
    xte, _ = load_data(False)
    x1 = xte[:1]

    with torch.no_grad():
        warm, timed = measure(lambda: model(x1))   # first call is truly the first forward
    res = {"warmup_ms": warm, "first_call_ms": warm[0], **pctl(timed),
           "mean_ms": float(np.mean(timed)), "std_ms": float(np.std(timed)),
           "min_ms": float(np.min(timed)), "max_ms": float(np.max(timed)),
           "throughput_per_s_from_p50": 1000.0 / pctl(timed)["p50"],
           "n_warmup": WARMUP, "n_reps": REPS, "threads": 1}
    res["cold_start_ratio_first_over_p50"] = warm[0] / res["p50"]
    print(json.dumps({k: v for k, v in res.items() if k != "warmup_ms"}, indent=2))
    print("warm-up calls (ms):", [round(v, 3) for v in warm])
    np.savetxt(RESULTS_DIR / "latency_samples.csv", timed, header="latency_ms", comments="")
    (RESULTS_DIR / "latency.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(timed, bins=30)
    for q, c in (("p50", "g"), ("p95", "orange"), ("p99", "r")):
        ax[0].axvline(res[q], color=c, ls="--", label=f"{q}={res[q]:.3f} ms")
    ax[0].set_xlabel("latency (ms)")
    ax[0].set_ylabel("count")
    ax[0].set_title(f"Single-sample latency, {REPS} runs after {WARMUP} warm-up")
    ax[0].legend()
    seq = warm + timed[:20]
    ax[1].plot(range(len(seq)), seq, marker="o", ms=3)
    ax[1].axvline(WARMUP - 0.5, color="gray", ls=":", label="end of warm-up")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("call index")
    ax[1].set_ylabel("latency (ms, log)")
    ax[1].set_title("Cold start: first calls")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_hist.png", dpi=150)


if __name__ == "__main__":
    main()
