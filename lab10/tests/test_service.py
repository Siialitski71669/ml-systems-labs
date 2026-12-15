import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from regression import accuracy, THRESHOLD
from service import app, preprocess, ROOT


def test_preprocess():
    x = preprocess([[0, 1] * 14 for _ in range(28)])
    assert x.shape == (28, 28) and x.dtype == np.float32
    np.testing.assert_allclose(x[0,:2], [-.286/.353, .714/.353], rtol=1e-6)


@pytest.mark.parametrize("value", [-.01, 1.01, True, None, "1", float("nan"), float("inf")])
def test_bad_pixel(value):
    with pytest.raises(ValueError):
        preprocess([[value]*28]*28)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app.state, "log", tmp_path / "requests.jsonl")
    with TestClient(app) as c:
        yield c


def test_api(client):
    model = app.state.model
    assert client.get("/health").json() == {"ready": True}
    fixed = np.load(ROOT / "tests/fixed.npz")
    payload = {"image": (fixed["images"][0]/255).tolist()}
    result = client.post("/predict", json=payload)
    assert result.status_code == 200
    p = result.json()["probabilities"]
    assert len(p) == 10 and min(p) >= 0 and sum(p) == pytest.approx(1)
    assert app.state.model is model
    health, row = map(json.loads, app.state.log.read_text().splitlines())
    assert health["status"] == 200 and len(row["input_hash"]) == 64
    assert row["prediction"] == np.argmax(p) and row["confidence"] == max(p)
    assert row["latency_ms"] > 0 and row["time"]


@pytest.mark.parametrize("image", [[], [[0]*27]*28, [[0]*28]*29, [[-1]*28]*28,
                                   [[1.1]*28]*28, [[True]*28]*28, None])
def test_invalid(client, image):
    response = client.post("/predict", json={"image": image})
    assert response.status_code == 400 and response.json()["detail"]
    assert json.loads(app.state.log.read_text())["status"] == 400


def test_malformed(client):
    assert client.post("/predict", content=b"{").status_code == 400
    assert client.post("/predict", json={}).status_code == 400


def test_regression():
    score = accuracy()
    print(f"Accuracy {score:.4f}, threshold {THRESHOLD:.4f}")
    assert score >= THRESHOLD


def test_ci_negative_control():
    if os.getenv("LAB10_FAIL") == "true":
        pytest.fail("Deliberately failing workflow_dispatch run")
