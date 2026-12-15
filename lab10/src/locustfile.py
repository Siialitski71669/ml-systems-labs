import random
from pathlib import Path
import numpy as np
from locust import HttpUser, task

images = np.load(Path(__file__).resolve().parents[1] / "tests/fixed.npz")["images"]
payloads = [{"image": x.tolist()} for x in images / 255]


class FashionUser(HttpUser):
    @task
    def classify(self):
        self.client.post("/predict", json=random.choice(payloads))
