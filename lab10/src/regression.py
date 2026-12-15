import numpy as np
from service import ROOT, preprocess, load, predict

THRESHOLD = 0.8986 - 0.02


def accuracy():
    fixed = np.load(ROOT / "tests/fixed.npz")
    images, labels = fixed["images"], fixed["labels"]
    assert images.shape == (1000,28,28) and labels.shape == (1000,)
    model = load()
    batch = np.stack([preprocess((img / 255).tolist()) for img in images])
    return float((predict(model, batch).argmax(1) == labels).mean())


if __name__ == "__main__":
    score = accuracy()
    print(f"Accuracy {score:.4f}, threshold {THRESHOLD:.4f}")
    assert score >= THRESHOLD
