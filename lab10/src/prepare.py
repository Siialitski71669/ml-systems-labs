import numpy as np
from service import ROOT

raw = ROOT.parent / "data/FashionMNIST/raw"
train = np.memmap(raw / "train-images-idx3-ubyte", dtype="u1", offset=16,
                  mode="r", shape=(60000, 784))
np.save(ROOT / "results/reference.npy", train.mean(axis=1) / 255)
images = np.fromfile(raw / "t10k-images-idx3-ubyte", "u1", 784000, offset=16)
labels = np.fromfile(raw / "t10k-labels-idx1-ubyte", "u1", 1000, offset=8)
np.savez_compressed(ROOT / "tests/fixed.npz", images=images.reshape(1000,28,28), labels=labels)
