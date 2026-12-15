# EMU427 Term Project — Variable Neighborhood Search for the Aircraft Landing Problem (ALP)

This repository contains the complete source code, OR-Library benchmark dataset utilities, raw experimental outputs, and table/figure reproduction scripts for the **EMU427** term project on solving the static single-runway **Aircraft Landing Problem (ALP)** using **Variable Neighborhood Search (VNS)**.

## Repository Structure
- `src/vns_alp.py`: Baseline VNS solver with greedy earliest-feasible timing decoder
- `src/vns_alp_improved.py`: Improved VNS with Coupled-Block Timing Decoder & VND
- `scripts/download_airland.py`: Automated downloader for OR-Library `airland1.txt`–`airland13.txt`
- `scripts/generate_tables_and_figures.py`: Reproduces summary tables (CSV/LaTeX) and figures (PNG)
- `data/`: OR-Library benchmark instances (`airland1.txt` to `airland13.txt`)
- `results/`: Raw experimental CSV logs, summary tables, and figures

## Quick Start
```bash
pip install -r requirements.txt
python scripts/download_airland.py
python src/vns_alp.py --data-dir data --output results/baseline_vns_results.csv --runs 3 --max-time 1.5
python src/vns_alp_improved.py --data-dir data --output results/improved_vns_results.csv --runs 3 --max-time 1.5
python scripts/generate_tables_and_figures.py --results-dir results
```
