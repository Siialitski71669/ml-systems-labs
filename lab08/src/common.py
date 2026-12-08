"""Shared helpers for Lab 8: data, model, training, pruning, distillation,
quantization wrappers, size and latency measurement."""
from __future__ import annotations

import copy
import io
import platform
import random
import statistics
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.ao.quantization import DeQuantStub, QuantStub
from torchvision import datasets

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = LAB_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
MEAN, STD = 0.2860, 0.3530  # Fashion-MNIST statistics


# ----------------------------------------------------------------- setup
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_backend() -> str:
    """fbgemm for Intel/AMD (x86), qnnpack for Apple Silicon / ARM."""
    return "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"


def setup() -> str:
    """Seed everything, use 1 CPU thread (stable timings), select quant backend."""
    set_seed()
    torch.set_num_threads(1)
    backend = get_backend()
    torch.backends.quantized.engine = backend
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    return backend


# ------------------------------------------------------------------ data
def load_fashion_mnist():
    """Returns x_train, y_train, x_test, y_test as normalized CPU tensors."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)

    def prep(ds):
        x = ((ds.data.float() / 255.0 - MEAN) / STD).unsqueeze(1).contiguous()
        return x, ds.targets.clone()

    xtr, ytr = prep(tr)
    xte, yte = prep(te)
    return xtr, ytr, xte, yte


def calibration_indices(n_total: int, n: int = 500, seed: int = SEED) -> np.ndarray:
    return np.random.RandomState(seed).choice(n_total, size=n, replace=False)


# ----------------------------------------------------------------- model
class SmallCNN(nn.Module):
    """Quantization-ready CNN (QuantStub/DeQuantStub are identity in fp32)."""

    def __init__(self, c1: int = 16, c2: int = 32, hidden: int = 256):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse(self) -> None:
        torch.ao.quantization.fuse_modules(
            self,
            [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]],
            inplace=True,
        )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# -------------------------------------------------------------- training
def train(model, x, y, epochs=5, batch_size=128, lr=1e-3,
          teacher=None, temperature=4.0, alpha=0.7):
    """Plain training, or knowledge distillation if `teacher` is given.
    KD loss = alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE."""
    g = torch.Generator().manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if teacher is not None:
        teacher.eval()
    n = x.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(xb)
                kd = F.kl_div(
                    F.log_softmax(logits / temperature, dim=1),
                    F.softmax(t_logits / temperature, dim=1),
                    reduction="batchmean",
                ) * temperature ** 2
                loss = alpha * kd + (1 - alpha) * loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(model, x, y, bs: int = 1000) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


# ------------------------------------------------- model variants (cached)
def _load_or_none(path: Path, model: nn.Module):
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model.eval()
    return None


def build_baseline(xtr, ytr, epochs: int = 5) -> SmallCNN:
    path = CKPT_DIR / "baseline.pt"
    set_seed()
    m = SmallCNN()
    cached = _load_or_none(path, m)
    if cached is not None:
        return cached
    train(m, xtr, ytr, epochs=epochs)
    torch.save(m.state_dict(), path)
    return m


def build_pruned(baseline, xtr, ytr, amount: float = 0.7, finetune_epochs: int = 2) -> SmallCNN:
    """Global L1 unstructured pruning of all conv/linear weights + fine-tuning."""
    path = CKPT_DIR / "pruned.pt"
    m = SmallCNN()
    cached = _load_or_none(path, m)
    if cached is not None:
        return cached
    set_seed()
    m = copy.deepcopy(baseline)
    targets = [(mod, "weight") for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
    train(m, xtr, ytr, epochs=finetune_epochs, lr=5e-4)
    for mod, name in targets:
        prune.remove(mod, name)  # bake the mask into the weights
    torch.save(m.state_dict(), path)
    return m.eval()


def build_distilled(teacher, xtr, ytr, epochs: int = 5) -> SmallCNN:
    """Smaller student (8/16 channels, 64 hidden) trained with KD from baseline."""
    path = CKPT_DIR / "distilled.pt"
    set_seed()
    m = SmallCNN(c1=8, c2=16, hidden=64)
    cached = _load_or_none(path, m)
    if cached is not None:
        return cached
    train(m, xtr, ytr, epochs=epochs, teacher=teacher)
    torch.save(m.state_dict(), path)
    return m


# ---------------------------------------------------------- quantization
def dynamic_quantize(model) -> nn.Module:
    """Post-training dynamic quantization: int8 weights for nn.Linear,
    activations quantized on the fly (conv layers stay fp32)."""
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8
    )


def static_quantize(model, calib_x, backend: str, batch_size: int = 50) -> nn.Module:
    """Post-training static quantization (eager mode): fuse, observe on the
    calibration data, convert."""
    m = copy.deepcopy(model).eval()
    m.fuse()
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)
    with torch.no_grad():
        for i in range(0, len(calib_x), batch_size):
            m(calib_x[i:i + batch_size])
    torch.ao.quantization.convert(m, inplace=True)
    return m


# ------------------------------------------------- size and weight stats
def _state_bytes(model) -> bytes:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def size_kb(model) -> float:
    return len(_state_bytes(model)) / 1024


def size_kb_compressed(model) -> float:
    """zlib-compressed state_dict: shows the benefit of sparsity, which the
    dense file size hides."""
    return len(zlib.compress(_state_bytes(model), 9)) / 1024


def weight_sparsity(model) -> float:
    zeros = total = 0
    for p in model.parameters():
        if p.dim() > 1:
            zeros += (p == 0).sum().item()
            total += p.numel()
    return zeros / total if total else float("nan")


# --------------------------------------------------------------- latency
def median_ms(fn, repeats: int, warmup: int = 1) -> float:
    """Warm up, repeat, return the median in milliseconds (never one run)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


@torch.no_grad()
def bench_torch(model, x) -> dict:
    """Batch-256 latency (7 repeats) and single-sample latency (100 repeats)."""
    model.eval()
    xb, x1 = x[:256], x[:1]
    return {
        "batch256_ms": median_ms(lambda: model(xb), repeats=7),
        "single_ms": median_ms(lambda: model(x1), repeats=100),
    }
