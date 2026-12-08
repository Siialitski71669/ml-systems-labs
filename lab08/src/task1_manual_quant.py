"""Task 1: manual symmetric quantization of a weight tensor (8/4/2 bit,
per-tensor vs per-channel), MSE measurement, and effect on model accuracy."""
import copy
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from common import RESULTS_DIR, build_baseline, evaluate, load_fashion_mnist, setup


def quantize_symmetric(w: torch.Tensor, bits: int, per_channel: bool):
    """scale = max(|W|) / qmax, zero-point = 0.
    qmax = 2^(bits-1) - 1 -> 127 (int8), 7 (4-bit), 1 (2-bit).
    per_channel: one scale per output channel (dim 0)."""
    qmax = 2 ** (bits - 1) - 1
    w2 = w.reshape(w.shape[0], -1)
    absmax = w2.abs().amax(dim=1, keepdim=True) if per_channel else w2.abs().max()
    scale = (absmax / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(w2 / scale), -qmax, qmax).to(torch.int8)  # int8 container
    w_hat = (q.float() * scale).reshape(w.shape)
    return q, scale, w_hat


def main() -> None:
    setup()
    xtr, ytr, xte, yte = load_fashion_mnist()
    model = build_baseline(xtr, ytr)
    base_acc = evaluate(model, xte, yte)

    w = model.fc1.weight.detach().clone()  # the tensor analysed by hand
    rows = []
    for bits in (8, 4, 2):
        for per_channel in (False, True):
            q, scale, w_hat = quantize_symmetric(w, bits, per_channel)
            mse = torch.mean((w - w_hat) ** 2).item()
            sqnr = 10 * torch.log10(torch.mean(w ** 2) / torch.mean((w - w_hat) ** 2)).item()

            # fake-quantize ALL conv/linear weights, measure accuracy
            m = copy.deepcopy(model)
            for mod in m.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    mod.weight.data = quantize_symmetric(mod.weight.data, bits, per_channel)[2]
            acc = evaluate(m, xte, yte)

            rows.append({
                "bits": bits,
                "granularity": "per-channel" if per_channel else "per-tensor",
                "n_scales": scale.numel(),
                "unique_levels_used": int(torch.unique(q).numel()),
                "mse": mse,
                "sqnr_db": sqnr,
                "model_acc_all_layers_quantized": acc,
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "manual_quant.csv", index=False)
    print(f"fp32 baseline accuracy: {base_acc:.4f}")
    print(f"tensor: fc1.weight shape={tuple(w.shape)}, max|W|={w.abs().max():.4f}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3e}" if v < 0.01 else f"{v:.4f}"))
    (RESULTS_DIR / "manual_quant_meta.json").write_text(json.dumps(
        {"fp32_accuracy": base_acc, "tensor": "fc1.weight", "shape": list(w.shape)}, indent=2))

    # plot: MSE per bit width, per-tensor vs per-channel
    pivot = df.pivot(index="bits", columns="granularity", values="mse").sort_index(ascending=False)
    ax = pivot.plot(kind="bar", logy=True, figsize=(6, 4))
    ax.set_ylabel("MSE (log scale)")
    ax.set_xlabel("bit width")
    ax.set_title("Manual symmetric quantization of fc1.weight")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "manual_quant_mse.png", dpi=150)


if __name__ == "__main__":
    main()
