# Backtest Overfitting Verification Suite

This repository contains the replication and verification pipeline for the study:
"What do backtest-overfitting scores measure?" (TMLR research project).

## Purpose
The project evaluates what combinatorial and fold-based overfitting statistics
measure across equity and ETF universes under historical market data, examining
seam-date boundary conditions, combinatorial dependence, and implied PBO models.

## Setup
1. Ensure Python 3.10+ is installed.
2. Install exact pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run
Run the unified verification orchestrator:
- **Smoke test** (fast end-to-end check on synthetic data):
  ```bash
  python -m src.run_all --smoke --universe both
  ```
- **Full experimental pipeline**:
  ```bash
  python -m src.run_all --universe both
  ```
- **Universe options**: `--universe {stellar, etf, both}`
- **Unit test suite**:
  ```bash
  pytest -v tests/test_suite.py
  ```

## Repository Layout
```text
README.md                 # Project documentation and reproduction guide
requirements.txt          # Pinned exact package dependencies
.gitignore                # Ignored data, archives, outputs, caches
src/
  config.py               # Universe definitions, seeds, dates, paths
  reporting.py            # Standardized test report formatter and hashing
  run_all.py              # Memory-aware orchestrator
  pipeline/               # Data ingest, seam fix, features, CV, portfolio, grids
  audits/                 # Data and environment audit test scripts (T00-T08)
  foldscore/              # Single-model fold score evaluation (T10-T16)
  multitrial/             # Combinatorial multi-trial analysis (T20-T32)
  costs/                  # Portfolio turnover and net cost sweeps (T40-T42)
  robustness/             # Seam before/after and IS-slice sensitivity (T50-T51)
  figures/                # Publication figures generator (G01-G08)
  packaging/              # Numbers export and anonymized packaging (T90-T92)
tests/
  test_suite.py           # Comprehensive pytest suite (U01 items 1-12)
```
