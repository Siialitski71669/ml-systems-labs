"""Task 4: thread scaling, speedup vs ideal linear speedup."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch

from common import RESULTS_DIR, load_baseline, load_data, measure, pctl, setup

BATCH = 256  # single-sample inference is too small to parallelise; also report it


def main() -> None:
    setup()
    model = load_baseline()
    xte, _ = load_data(False)
    max_threads = psutil.cpu_count(logical=True)
    counts = sorted({t for t in (1, 2, 4, 8, max_threads) if t <= max_threads})
    print("thread counts:", counts, "(physical cores:", psutil.cpu_count(logical=False), ")")

    rows = []
    with torch.no_grad():
        for t in counts:
            torch.set_num_threads(t)
            xb, x1 = xte[:BATCH], xte[:1]
            _, tb = measure(lambda: model(xb))
            _, ts = measure(lambda: model(x1))
            rows.append({"threads": t, "batch_p50_ms": pctl(tb)["p50"],
                         "single_p50_ms": pctl(ts)["p50"]})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df["batch_speedup"] = df["batch_p50_ms"].iloc[0] / df["batch_p50_ms"]
    df["single_speedup"] = df["single_p50_ms"].iloc[0] / df["single_p50_ms"]
    df["ideal_speedup"] = df["threads"] / df["threads"].iloc[0]
    df["batch_efficiency"] = df["batch_speedup"] / df["ideal_speedup"]
    df.to_csv(RESULTS_DIR / "threads.csv", index=False)
    print(df.to_string(index=False))

    # where does it stop improving? first count whose gain over previous is < 10%
    stop = None
    for prev, cur in zip(df.itertuples(), list(df.itertuples())[1:]):
        if cur.batch_speedup / prev.batch_speedup < 1.10:
            stop = int(cur.threads)
            break
    print(f"batch-{BATCH}: gain over previous count falls below 10% at threads = {stop}")
    (RESULTS_DIR / "threads_summary.json").write_text(json.dumps(
        {"batch": BATCH, "max_threads": max_threads, "stops_improving_at": stop}, indent=2))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(df["threads"], df["batch_speedup"], marker="o", label=f"batch {BATCH}")
    ax.plot(df["threads"], df["single_speedup"], marker="s", label="single sample")
    ax.plot(df["threads"], df["ideal_speedup"], "k--", label="ideal linear")
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_xticks(df["threads"])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "threads.png", dpi=150)


if __name__ == "__main__":
    main()
