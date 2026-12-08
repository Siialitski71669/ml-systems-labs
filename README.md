# ml-systems-labs

Individual labs and project for *Introduction to Machine Learning Systems* (Reddi).

## Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Layout
Each `labNN/` has `report.md`, `src/` and `results/`. Data is downloaded into `data/`
(git-ignored) by the scripts. `project/` holds the course project.

| Lab | Topic |
|---|---|
| lab08 | Quantization and export (`bash lab08/src/run_all.sh`) |
