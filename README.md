# EMU427 Term Project (Group Tayyare): Multi-Start VNS for the Static Single- and Multi-Runway Aircraft Landing Problem

Report: `EMU427_Tayar_Akin_Baslar_Altin.pdf`.

## Repository layout
- `src/vns_alp.py`: solver (Numba coupled-block decoder, multi-start VNS, experiment runners). `src/vns_alp_improved.py` is an alias.
- `scripts/run_experiments.py`: runs baseline, tuning, ablation, schedules and the full benchmark.
- `scripts/generate_tables_and_figures.py`: rebuilds Figures 1-5 (`figures/`) and `results/reproduced_tables.md`.
- `scripts/download_data.py`: re-downloads OR-Library `airland1-13.txt` into `data/`.
- `data/`: the 13 OR-Library instances.
- `results/`: raw and summary CSVs used in the report.

## Installation
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run one instance
```bash
python src/vns_alp.py --instance airland8 --runways 1 --seed 42
```

## Reproduce the report (run from repo root)
```bash
python scripts/run_experiments.py --experiment baseline
python scripts/run_experiments.py --experiment tuning
python scripts/run_experiments.py --experiment ablation
python scripts/run_experiments.py --experiment schedules
python scripts/run_experiments.py --experiment full
python scripts/generate_tables_and_figures.py
```
