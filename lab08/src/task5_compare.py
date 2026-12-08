"""Task 5: baseline, pruned, distilled, dynamic quant, static quant,
pruned+quant, distilled+quant -> one table and accuracy/latency/size plots."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (RESULTS_DIR, bench_torch, build_baseline, build_distilled, build_pruned,
                    calibration_indices, count_params, dynamic_quantize, evaluate,
                    load_fashion_mnist, setup, size_kb, size_kb_compressed, static_quantize,
                    weight_sparsity)


def main() -> None:
    backend = setup()
    xtr, ytr, xte, yte = load_fashion_mnist()
    calib = xtr[calibration_indices(len(xtr), 500)]

    base = build_baseline(xtr, ytr)
    pruned = build_pruned(base, xtr, ytr)
    student = build_distilled(base, xtr, ytr)

    # (name, model, fp32 source of the weights)
    variants = [
        ("baseline", base, base),
        ("pruned", pruned, pruned),
        ("distilled", student, student),
        ("dynamic quant", dynamic_quantize(base), base),
        ("static quant", static_quantize(base, calib, backend), base),
        ("pruned + static quant", static_quantize(pruned, calib, backend), pruned),
        ("distilled + static quant", static_quantize(student, calib, backend), student),
    ]

    rows = []
    for name, m, src in variants:
        row = {
            "variant": name,
            "accuracy": evaluate(m, xte, yte),
            "size_kb": size_kb(m),
            "size_zlib_kb": size_kb_compressed(m),
            "params": count_params(src),
            "weight_sparsity": weight_sparsity(src),
            **bench_torch(m, xte),
        }
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "variants.csv", index=False)

    # markdown table (no tabulate dependency)
    header = ("| Variant | Accuracy | Size (KB) | Size zlib (KB) | Params | Sparsity | "
              "Latency batch-256 (ms) | Latency single (ms) |")
    lines = [header, "|" + "---|" * 8]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['accuracy']:.4f} | {r['size_kb']:.1f} | {r['size_zlib_kb']:.1f} | "
            f"{r['params']:,} | {r['weight_sparsity']:.0%} | {r['batch256_ms']:.2f} | {r['single_ms']:.3f} |"
        )
    (RESULTS_DIR / "variants.md").write_text(f"Backend: {backend}\n\n" + "\n".join(lines) + "\n")

    # plots: accuracy vs latency (2 views) and accuracy vs size
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    panels = [("single_ms", "single-sample latency (ms, median of 100)", False),
              ("batch256_ms", "batch-256 latency (ms, median of 7)", False),
              ("size_kb", "state_dict size (KB, log scale)", True)]
    for ax, (col, label, logx) in zip(axes, panels):
        ax.scatter(df[col], df["accuracy"])
        for _, r in df.iterrows():
            ax.annotate(r["variant"], (r[col], r["accuracy"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel(label)
        ax.set_ylabel("test accuracy")
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Fashion-MNIST variants (CPU, 1 thread, backend={backend})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "variants_plot.png", dpi=150)

    (RESULTS_DIR / "variants.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
