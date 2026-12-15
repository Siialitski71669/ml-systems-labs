"""Start a local server, run four Locust processes and retain their CSV files."""
import csv
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
url = "http://127.0.0.1:18761"
out = root / "results/locust"
out.mkdir(exist_ok=True)
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service:app",
                           "--port", "18761", "--no-access-log"], cwd=root / "src")
try:
    for _ in range(100):
        if server.poll() is not None:
            raise RuntimeError("Server exited")
        try:
            with urlopen(url + "/health", timeout=1) as r:
                if r.status == 200:
                    break
        except OSError:
            time.sleep(.2)
    else:
        raise TimeoutError("Server unavailable")
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["users","requests","failures","p50_ms","p95_ms","p99_ms"])
        for n in [1,10,50,100]:
            prefix = out / str(n)
            subprocess.run([sys.executable, "-m", "locust", "-f", "src/locustfile.py",
                            "--headless", "-H", url, "-u", str(n), "-r", str(n),
                            "-t", "30s", "--csv", str(prefix)], cwd=root, check=True)
            with open(str(prefix)+"_stats.csv", newline="") as stats:
                row = next(r for r in csv.DictReader(stats) if r["Name"] == "/predict")
            writer.writerow([n]+[row[k] for k in ("Request Count","Failure Count","50%","95%","99%")])
finally:
    server.terminate()
    server.wait()
