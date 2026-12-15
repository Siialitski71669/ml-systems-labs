# Lab 10 — Deployment and MLOps

## 1. Prototype and contract

I selected the Lab 8 FP32 SmallCNN export for Fashion-MNIST. Keep both
`lab08/results/baseline.onnx` and its external weights `baseline.onnx.data` together.
Lab 8 recorded full argmax agreement with PyTorch. The FastAPI lifespan creates
one ONNX Runtime CPU session per worker with one intra-op thread. The prototype
uses one worker. GET /health reports readiness.

POST /predict accepts a JSON object with one field, image, containing 28 rows
of 28 grayscale numbers in [0,1]. The server rejects booleans, malformed JSON,
invalid dimensions and out-of-range pixels with HTTP 400 and a detail message.
It casts to float32, applies (x − 0.2860) / 0.3530 and adds batch and channel axes.
The response field probabilities contains ten softmax values in class order
(T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot).

## 2. Validation and release checks

The first 1,000 Fashion-MNIST test images and labels are frozen in
`tests/fixed.npz`. Using the Lab 8 FP32 accuracy, the minimum acceptable
accuracy is 0.8986 − 0.0200 = **0.8786**. The deployed inference functions
classified **909/1000** correctly, clearing the gate by 3.04 percentage points
(`results/regression.txt`). The fixed subset and full test set differ, so this
does not establish an accuracy improvement.

The local ASGI check exercised health, four invalid requests and 9,000 valid
predictions, checking status and probability normalization. The pytest suite
also checks the preprocessing values, model reuse, logging and regression.
All 19 pytest tests passed locally. Enabling LAB10_FAIL produced exactly
one intentional failure and 18 passes. See `results/pytest.txt` and
`results/pytest_negative.txt`. These local checks are separate from hosted CI.
The initial ASGI run used FastAPI 0.162.3. The subsequent TestClient and HTTP
runs used Python 3.11, FastAPI 0.115.12, Uvicorn 0.34.2, HTTPX 0.28.1,
ONNX Runtime 1.18.0, NumPy 1.26.4 and Locust 2.37.14.

## 3. Latency

Locust sent **54,281 POST requests with zero failures** to a single
Uvicorn worker on localhost. Each level ran for 30 seconds including a
one-second ramp, with one persistent client per user, random test images
and no think time. Percentiles use Locust's rounded response-time buckets.
See `results/locust/summary.csv` and the per-level CSV files.

| Users | Requests | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 8617 | 0 | 3 | 5 | 7 |
| 10 | 13405 | 0 | 20 | 31 | 40 |
| 50 | 15596 | 0 | 88 | 120 | 140 |
| 100 | 16663 | 0 | 170 | 210 | 250 |

Lab 9 measured 0.23415 / 0.33135 / 0.38835 ms for p50 / p95 / p99
on single-image PyTorch inference (`lab09/results/latency.json`). The
single-user HTTP median was 12.8 times that offline median.
Lab 9 also recorded 0.0615 ms as the ONNX Runtime median of trial medians.
The HTTP test covers client serialization, loopback transport, validation,
inference and response handling. Different model exports and runtimes
prevent attributing the entire gap to networking.

At 100 users the median was 56.7 times
the single-user median. Synchronous inference and file writes occupy the
event loop, so more simultaneous requests can increase queueing. The load
generator shares CPU resources with the service. An additional in-process
ASGI experiment (`results/asgi.csv`) excludes TCP and uses pre-encoded bodies.

## 4. Monitoring and response

The middleware appends UTC time, path, method, status, SHA-256 of the raw
body, prediction, confidence, brightness and latency in milliseconds to
`logs/requests.jsonl`. Missing fields are null. Server timing stops before
writing the record. See `results/requests_sample.jsonl` for examples.

A two-sample KS test compares mean pixel intensity per image in the latest
500 successful predictions with 60,000 training images. The threshold is
p < 0.01. The demonstration replays the same 500 images after adding 0.2
and clipping to [0,1]. The monitor appends decisions to `logs/alerts.jsonl`.
The saved evidence is in `results/alerts.jsonl`.

| Window | KS statistic | p-value | Alert |
|---|---:|---:|---|
| Original | 0.03738 | 0.48073 | No |
| Brighter | 0.55633 | 5.36 × 10⁻¹⁴⁵ | Yes |

**Retraining policy.** Evaluate once per UTC day using 500 fresh successful
predictions. Mark insufficient days as missing and break the streak. Trigger
a retraining review after three consecutive daily alerts or a relative accuracy
drop greater than 5% on the latest 1,000 newly labeled examples against the
0.8986 baseline (accuracy below 0.85367). Check input pipeline changes and
label quality first. Train on reviewed data, rerun regression and load checks,
canary the candidate and keep the prior artifact available for rollback.
This policy requires delayed labels and a scheduler. The simulated alert
alone does not trigger retraining.

**Hidden technical debt**

1. Brightness can stay constant while clothing classes change. Track class
   frequencies and per-class accuracy on delayed labels to detect blind spots.
2. Synchronous JSONL writes and full log scans will become expensive as traffic
   grows. Move writes to a bounded queue, rotate logs and retain rolling summaries.

## 5. Reproduction and CI

Run from the repository root with Python 3.11 in a virtual environment.

```powershell
python -m pip install -r lab10/requirements.txt
python -m pytest -v -s lab10/tests
python lab10/src/local_run.py
python lab10/src/load_test.py
python -m uvicorn service:app --app-dir lab10/src --port 8000
```

The last command starts the interactive service. Run `python lab10/src/monitor.py`
after collecting 500 successful predictions. The optional preparation script
rebuilds the fixtures from the existing Fashion-MNIST IDX files in data/.

GitHub Actions runs on every push. For the deliberate failure, manually run
Lab 10 on the default branch with fail_demo enabled. Only the negative control
will deliberately fail. Run again with the flag disabled for the normal checks.

Both runs used commit `96b82a5` on master.

- [Run 1](https://github.com/Siialitski71669/ml-systems-labs/actions/runs/49565569539) passed on push, including the Locust workload.
- [Run 2](https://github.com/Siialitski71669/ml-systems-labs/actions/runs/49566200664/job/152619000388) failed as intended with `fail_demo` enabled. Only `test_ci_negative_control` failed. The other 18 tests passed.
