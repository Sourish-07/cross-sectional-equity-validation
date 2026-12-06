# Full-stock and ETF results

These directories are on the `paper2-validation-diagnostics` branch. They contain saved output from both historical market universes.

| Evidence | Full-stock universe | ETF universe |
| --- | --- | --- |
| Split metrics and per-trial grid records | [Processed Parquet files](stellar/processed/) | [Processed Parquet files](etf/processed/) |
| Single-model predictions | [Prediction archive](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/download/submission-3-reproduction-v1/market-prediction-checkpoints.zip), member `data/stellar/processed/predictions.parquet` | [Predictions Parquet](etf/processed/predictions.parquet) |
| Run summaries, reports, and exit codes | [Full-stock reports](../reproduction/legacy/stellar/) | [ETF reports](../reproduction/legacy/stellar_etf/) |
| Historical diagnostic figures | [Report-backed full-stock plots and inputs](../reproduction/market-figures/README.md) | [Report-backed ETF plots and inputs](../reproduction/market-figures/README.md) |

The [full-stock CV sidecar](stellar/processed/cv_stream_work/fold_auc.json) contains the 20 saved fold AUCs. The two universes' open [T10 reports](../reproduction/market-figures/README.md) also record their fold-level results.

The processed trees include the 7-, 15-, and 30-trial grids, the alternate in-sample slices, and the saved winner refits. See [the evidence guide](../reproduction/README.md) for figure generation, input hashes, and the primary paper replay. Both prediction files and all 455 grid and split files are also available as bulk downloads in the [Submission 3 release](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/tag/submission-3-reproduction-v1). The full-stock prediction file exceeds GitHub's ordinary Git file limit.

The [historical archive](../reproduction/stellar-archive.md) catalogs earlier reruns, additional score records, and older code. It also lists the local-only input classes, including the exact raw market snapshots and feature arrays used for fitting.

The [full-stock](../reproduction/legacy/stellar/B03_multitrial_run.txt) and [ETF](../reproduction/legacy/stellar_etf/B03_multitrial_run.txt) B03 reports identify the resumed training runs. Each finalized 45 splits × 30 trials, totaling 1,350 rows per universe. The reported 9,507 seconds and 772 seconds cover the resumed stages, which began with 20 and 41 usable split checkpoints, respectively. The complete original compute time includes the earlier work that created those checkpoints.
