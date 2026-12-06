# Full-stock and ETF results

These directories are on the `paper2-validation-diagnostics` branch. They contain saved output from both historical market universes.

| Evidence | Full-stock universe | ETF universe |
| --- | --- | --- |
| Split metrics and per-trial grid records | [Processed Parquet files](stellar/processed/) | [Processed Parquet files](etf/processed/) |
| Single-model predictions | [Prediction archive](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/download/submission-3-reproduction-v1/market-prediction-checkpoints.zip), member `data/stellar/processed/predictions.parquet` | [Predictions Parquet](etf/processed/predictions.parquet) |
| Run summaries, reports, and exit codes | [Full-stock reports](../reproduction/legacy/stellar/) | [ETF reports](../reproduction/legacy/stellar_etf/) |
| Saved diagnostic figures | [PNG files and source notes](../reproduction/legacy/figures/) | [PNG files and source notes](../reproduction/legacy/figures/). ETF-specific versions carry the `stellar_etf-` prefix |

The processed trees include the 7-, 15-, and 30-trial grids, the alternate in-sample slices, and the saved winner refits. See [the evidence guide](../reproduction/README.md) for figure generation, input hashes, and the primary paper replay. Both prediction files and all 455 grid and split files are also available as bulk downloads in the [Submission 3 release](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/tag/submission-3-reproduction-v1). The full-stock prediction file exceeds GitHub's ordinary Git file limit.

The [historical archive](../reproduction/stellar-archive.md) catalogs earlier reruns, additional score records, and older code. It also lists the local-only input classes, including the exact raw market snapshots and feature arrays used for fitting.
