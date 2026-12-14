"""Record the measurement environment (part of the protocol checklist)."""
import json
import os
import platform

import psutil
import torch

from common import RESULTS_DIR, cpu_name, setup


def main() -> None:
    setup()
    batt = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    info = {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch_default_threads": torch.get_num_threads(),
        "load_avg_1min": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "cpu_percent_idle_check": psutil.cpu_percent(interval=2.0),
        "battery_plugged_in": None if batt is None else batt.power_plugged,
        "battery_percent": None if batt is None else batt.percent,
    }
    print(json.dumps(info, indent=2))
    (RESULTS_DIR / "environment.json").write_text(json.dumps(info, indent=2))
    if info["cpu_percent_idle_check"] > 15:
        print("WARNING: CPU is not idle - close other apps before measuring.")
    if info["battery_plugged_in"] is False:
        print("WARNING: laptop is on battery - plug it in before measuring.")


if __name__ == "__main__":
    main()
