"""Shared helpers for Lab 9 (benchmarking). Measurement protocol lives in
../results/protocol.md; every script follows it."""
from __future__ import annotations

import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = LAB_DIR / "results"
CKPT = RESULTS_DIR / "baseline.pt"
ONNX_PATH = RESULTS_DIR / "baseline.onnx"
MEAN, STD = 0.2860, 0.3530

WARMUP = 10   # protocol: warm-up iterations
REPS = 100    # protocol: timed repetitions


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup() -> None:
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))


def load_data(train: bool):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=True)
    x = ((ds.data.float() / 255.0 - MEAN) / STD).unsqueeze(1).contiguous()
    return x, ds.targets.clone()


def train(model, x, y, epochs=3, batch_size=128, lr=1e-3):
    g = torch.Generator().manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def load_baseline() -> SmallCNN:
    if not CKPT.exists():
        raise SystemExit("Run prepare_model.py first (trains and exports the model).")
    m = SmallCNN()
    m.load_state_dict(torch.load(CKPT))
    return m.eval()


def measure(fn, warmup: int = WARMUP, reps: int = REPS):
    """Returns (warmup_times_ms, timed_times_ms). Every call is timed, so
    cold-start effects stay visible in the warm-up list."""
    def one():
        t0 = time.perf_counter_ns()
        fn()
        return (time.perf_counter_ns() - t0) / 1e6
    warm = [one() for _ in range(warmup)]
    timed = [one() for _ in range(reps)]
    return warm, timed


def pctl(ms, qs=(50, 95, 99)) -> dict:
    return {f"p{q}": float(np.percentile(ms, q)) for q in qs}


def cpu_name() -> str:
    try:
        import cpuinfo  # optional, not pinned
        return cpuinfo.get_cpu_info()["brand_raw"]
    except Exception:
        pass
    if platform.system() == "Linux":
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()
