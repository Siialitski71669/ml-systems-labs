"""Task 5: roofline-style experiment. Matmul (compute-heavy) vs element-wise
add (memory-heavy). Uses all default torch threads, fp32."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import LAB_DIR, RESULTS_DIR, cpu_name, measure, pctl, set_seed, setup

SIZES = [128, 256, 512, 1024, 2048]
ADD_N = [2 ** k for k in (16, 18, 20, 22, 24, 25)]   # up to 32M floats = 128 MB per array
WARM, REPS = 3, 15   # reduced from 10/100 because large ops take 100s of ms (stated in protocol)


def main() -> None:
    setup()
    set_seed()
    print("threads used:", torch.get_num_threads(), "| cpu:", cpu_name())
    rows = []
    with torch.no_grad():
        for n in SIZES:
            a, b = torch.randn(n, n), torch.randn(n, n)
            _, t = measure(lambda: torch.mm(a, b), WARM, REPS)
            sec = pctl(t)["p50"] / 1000
            rows.append({"op": "matmul", "size": n, "time_ms": sec * 1000,
                         "gflops": 2 * n ** 3 / sec / 1e9,
                         "bandwidth_gbs": 12 * n * n / sec / 1e9,
                         "ai_flop_per_byte": 2 * n ** 3 / (12 * n * n)})
            print(rows[-1])
        for N in ADD_N:
            a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
            _, t = measure(lambda: torch.add(a, b, out=c), WARM, REPS)
            sec = pctl(t)["p50"] / 1000
            rows.append({"op": "add", "size": N, "time_ms": sec * 1000,
                         "gflops": N / sec / 1e9,
                         "bandwidth_gbs": 3 * 4 * N / sec / 1e9,
                         "ai_flop_per_byte": N / (12 * N)})
            print(rows[-1])
    df = pd.DataFrame(rows)

    hw = json.loads((LAB_DIR / "src" / "hardware.json").read_text())
    published = hw.get("peak_gflops_fp32") and hw.get("peak_mem_bw_gbs")
    if published:
        peak_f, peak_b, src = hw["peak_gflops_fp32"], hw["peak_mem_bw_gbs"], f"published ({hw.get('source')})"
    else:  # fallback so the script still runs; the report must say so
        peak_f = df[df.op == "matmul"]["gflops"].max()
        peak_b = df[(df.op == "add") & (df["size"] == max(ADD_N))]["bandwidth_gbs"].max()
        src = "EMPIRICAL FALLBACK (hardware.json not filled in)"
    ridge = peak_f / peak_b
    df["pct_peak_flops"] = 100 * df["gflops"] / peak_f
    df["pct_peak_bw"] = 100 * df["bandwidth_gbs"] / peak_b
    df["bound"] = np.where(df["ai_flop_per_byte"] < ridge, "memory-bound", "compute-bound")
    df.to_csv(RESULTS_DIR / "roofline.csv", index=False)
    print(df.to_string(index=False))
    print(f"peaks: {peak_f:.1f} GFLOP/s, {peak_b:.1f} GB/s ({src}); ridge point = {ridge:.2f} FLOP/byte")
    (RESULTS_DIR / "roofline_summary.json").write_text(json.dumps(
        {"peak_gflops": peak_f, "peak_bw_gbs": peak_b, "peak_source": src,
         "ridge_flop_per_byte": ridge, "threads": torch.get_num_threads()}, indent=2))

    ai = np.logspace(-2, 3, 200)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ai, np.minimum(peak_f, peak_b * ai), "k-", label="roofline")
    for op, mk in (("matmul", "o"), ("add", "s")):
        d = df[df.op == op]
        ax.loglog(d["ai_flop_per_byte"], d["gflops"], mk, label=op)
        for _, r in d.iterrows():
            ax.annotate(str(int(r["size"])), (r["ai_flop_per_byte"], r["gflops"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    ax.axvline(ridge, color="gray", ls=":")
    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("Roofline (fp32, " + src.split(" (")[0].lower() + " peaks)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roofline.png", dpi=150)


if __name__ == "__main__":
    main()
