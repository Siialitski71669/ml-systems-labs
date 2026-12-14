"""Task 6: energy and carbon estimate with CodeCarbon (offline mode, no network).
One training run (3 epochs) and one inference run (20 passes over the 10k test
set, so that the energy is above measurement noise; reported per pass too)."""
import json
import os

import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker

from common import RESULTS_DIR, SmallCNN, load_baseline, load_data, set_seed, setup, train

COUNTRY = os.environ.get("COUNTRY_ISO", "POL")   # change to your country (ISO-3 code)
INFER_PASSES = 20


def tracked(name, fn):
    out = RESULTS_DIR / f"emissions_{name}.csv"
    if out.exists():
        out.unlink()
    tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY, project_name=f"lab09_{name}", output_dir=str(RESULTS_DIR),
        output_file=out.name, measure_power_secs=1, log_level="error", save_to_file=True)
    tracker.start()
    try:
        fn()
    finally:
        tracker.stop()
    return pd.read_csv(out).iloc[-1].to_dict()


def main() -> None:
    setup()
    set_seed()
    xtr, ytr = load_data(True)
    xte, _ = load_data(False)

    def run_train():
        train(SmallCNN(), xtr, ytr, epochs=3)

    model = load_baseline()

    def run_infer():
        with torch.no_grad():
            for _ in range(INFER_PASSES):
                for i in range(0, len(xte), 256):
                    model(xte[i:i + 256])

    tr = tracked("train", run_train)
    inf = tracked("inference", run_infer)
    n_inf = INFER_PASSES * len(xte)
    keep = ["duration", "emissions", "energy_consumed", "cpu_power", "ram_power",
            "cpu_model", "country_iso_code", "tracking_mode"]
    out = {
        "train_3_epochs": {k: tr.get(k) for k in keep},
        "inference": {k: inf.get(k) for k in keep},
        "inference_samples": n_inf,
        "inference_energy_per_1000_samples_kwh": inf["energy_consumed"] / n_inf * 1000,
        "inference_co2_per_1000_samples_kg": inf["emissions"] / n_inf * 1000,
        "train_to_inference_energy_ratio_per_run": tr["energy_consumed"] / (inf["energy_consumed"] / INFER_PASSES),
    }
    print(json.dumps(out, indent=2, default=str))
    (RESULTS_DIR / "energy.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
