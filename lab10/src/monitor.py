import json
from datetime import datetime, timezone
import numpy as np
from scipy.stats import ks_2samp
from service import ROOT


def check(window=500):
    from collections import deque
    recent = deque(maxlen=window)
    with (ROOT / "logs/requests.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["brightness"] is not None and row["status"] == 200:
                recent.append(row["brightness"])
    if len(recent) < window:
        raise ValueError("Insufficient predictions")
    ks = ks_2samp(np.load(ROOT / "results/reference.npy"), list(recent))
    event = dict(time=datetime.now(timezone.utc).isoformat(), n=window,
                 ks=float(ks.statistic), p=float(ks.pvalue), alert=bool(ks.pvalue < .01))
    with (ROOT / "logs/alerts.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")
    print(event)
    return event


if __name__ == "__main__":
    check()
