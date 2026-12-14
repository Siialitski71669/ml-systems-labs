"""Task 3: throughput vs batch size."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import RESULTS_DIR, load_baseline, load_data, measure, pctl, setup

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]


def main() -> None:
    setup()
    torch.set_num_threads(1)
    model = load_baseline()
    xte, _ = load_data(False)
    rows = []
    with torch.no_grad():
        for b in BATCHES:
            xb = xte[:b]
            _, timed = measure(lambda: model(xb))
            p = pctl(timed)
            rows.append({"batch": b, "p50_ms": p["p50"], "p95_ms": p["p95"],
                         "throughput_samples_per_s": b * 1000.0 / p["p50"],
                         "throughput_p95_latency": b * 1000.0 / p["p95"],
                         "latency_per_sample_ms": p["p50"] / b})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "throughput.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df["batch"], df["throughput_samples_per_s"], marker="o", label="median latency")
    ax[0].plot(df["batch"], df["throughput_p95_latency"], marker="s", ls="--", label="p95 latency")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("batch size")
    ax[0].set_ylabel("throughput (samples/s)")
    ax[0].set_title("Throughput vs batch size (1 thread)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(df["batch"], df["p50_ms"], marker="o")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("batch size")
    ax[1].set_ylabel("p50 batch latency (ms)")
    ax[1].set_title("Latency vs batch size")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "throughput.png", dpi=150)


if __name__ == "__main__":
    main()
