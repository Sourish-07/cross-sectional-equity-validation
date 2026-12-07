# Research files recovered from the local-only audit

The audit distinguished the local Python installations from the results of the research. The two environments contained 117 and 112 installed distributions. Every top-level item under both `site-packages` directories was accounted for by installed distribution records. Neither environment contained an editable installation or a direct local package install. The excluded environment paths also include interpreter launchers, activation scripts, development headers and package caches. Use [the paper dependencies](../requirements-paper.txt) or the [full pipeline dependencies](../requirements.txt) to recreate the environment.

## Historical research evidence

| Result recovered or verified | Public location |
| --- | --- |
| Older out-of-sample predictions and the older live-OOS predictions, 34,236,949 saved rows across both tables | [GitHub download](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/download/stellar-preserved-outputs-v1/historical-prediction-columns.zip), [manifest](historical-predictions-release.json), [column export](export_historical_predictions.py) |
| Portfolio-weight failure reproduced for both universes from public predictions | [Replay results](legacy/portfolio-weight-replay.json), [replay code](verify_portfolio_weights.py), and the original [full-stock](legacy/stellar/T08_portfolio_checks.txt) and [ETF](legacy/stellar_etf/T08_portfolio_checks.txt) reports |
| Execution logs with split durations, convergence warnings, interrupted work and failure traces | [Preserved logs and source hashes](legacy/run-logs/index.csv). Local profile paths were normalized and simple status messages are covered by the reports |
| Path, size and SHA-256 for the retained local market inputs, cached staging batches and return-bearing prediction source files | [Market source inventory](market-source-inventory.csv) |

The prediction archive contains dates, tickers and model output columns in their original row order. The export verifies every retained value against its original file. The original local work files also contain realized forward returns or features. Older duplicate files under both `_archive/data/processed/` and `_archive/results/processed/` map to the same exports by source SHA-256. The tables belong to the original empirical pipeline. [Submission 3 evidence map](paper-lineage.md)

The T08 replay reproduced a maximum absolute daily net weight of **0.0408333** in the full-stock universe on 2003-06-20. One position was clipped that day, and clipping occurred on 23 of 6,474 dates. The ETF maximum was **0.0000054273**, with no clipped positions. Both exceed the historical neutrality tolerance of **0.000001**. The replay uses only prediction columns and checks the weight constraints. Computing realized Sharpe and its implementation discrepancy also requires the forward-return panel.

## Submission 3 sources

The paper PDF, source and bibliography are in the [manuscript directory](../paper/submission-3/). The [anonymous supplement](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/download/submission-3-reproduction-v1/supplementary_evidence.zip) contains the public refit instructions. The cached 94-dataset cohort files matched the published adaptive UCR protocol, and the locally cached TabRepo configuration file matched the SHA-256 recorded by the budget audit. The [input guide](README.md#public-datasets-and-exact-snapshots) links those distributions, the pinned UCR files, the PMLB release, M4 and M5, TabArena scores, and French portfolio returns.

The exact merged market snapshots and feature and return arrays are scientifically useful and remain local while their redistribution rights are unverified. The inventory identifies them and earlier copies without exposing their values. The remaining local paths include temporary paper builds and instrument-level staging, discarded experiment variants, downloaded benchmark copies and old working notes. Use the outcome records and their manifests to identify the versions used in the paper.

To verify the new prediction archive as well as the paper evidence, run from the extension checkout:

```bash
python -m reproduction.verify --historical-predictions /path/to/historical-prediction-columns.zip
```
