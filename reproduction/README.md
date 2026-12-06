# Evidence and reproduction guide

## Trace the paper to the records

Use the [PDF page-by-page evidence map](paper-lineage.md) when reading the manuscript, including its appendix tables and figures.

| Result in the manuscript | Evidence | Implementation |
| --- | --- | --- |
| Exact and rounded ranks on overlapping panels | [TabArena draws and UCR comparisons](evidence/panel_rank_final/) | [Rank certificate](../src/multitrial/rank_panel_certificate.py), [panel replay](../src/multitrial/panel_rank_audit.py), [independent solver](verify_panel_integer.py) |
| Equal-budget random and adaptive search on UCR | [Protocol, trial ledger, and decisions](evidence/adaptive_ucr_verified/) | [Adaptive refit](../src/multitrial/adaptive_rank_audit.py), [matched winners](../src/multitrial/matched_search_comparison.py) |
| Budget expansion and order sensitivity | [TabRepo and TabArena split records](evidence/budget_rank_identified/) | [Nested-budget audit](../src/multitrial/budget_rank_audit.py) |
| Mean rank versus mean loss across folds | [Aggregation summary](evidence/rank_aggregation_verified/) | [Aggregation audit](../src/multitrial/rank_aggregation_audit.py) |
| Default-policy and matched-family checks | [TabRepo](evidence/selection_study_final/tabrepo/), [TabArena](evidence/tabarena_policy_primary/), [PMLB](evidence/pmlb_policy_verified/), [UCR](evidence/ucr_policy_primary/) | [Selection audit](../src/multitrial/selection_audit.py), [evidence build](../src/multitrial/build_submission_evidence.py) |
| Forecasting and validation-only checks | [M4](evidence/selection_study_final/m4/), [M4 replication](evidence/selection_study_final/m4_holdout/), [M5](evidence/m5_selection_final/), [rank warning](evidence/rank_warning/) | [M4 runner](../src/multitrial/run_m4_replication.py), [M5 runner](../src/multitrial/run_m5_selection.py), [warning audit](../src/multitrial/rank_warning.py) |
| Portfolio scope check | [Regional walk-forward scores](evidence/reference_audit_public/) | [Public regional metrics](../src/multitrial/rank_replay_metrics.py) |

The [manifest](evidence_manifest.json) ties input hashes to the LaTeX values. The verification command writes `evidence_values.tex`, `policy_disagreement.pdf`, `ucr_policy_gains.pdf`, and the rebuilt manifest. Pass `--check-figures` to compare the rebuilt figures to the [versions used in the PDF](../paper/submission-3/) after normalizing creation timestamps.

## Public datasets and exact snapshots

The [snapshot inventory](input-snapshots.json) gives local input paths, sizes, and SHA-256 hashes. A match establishes byte-level identity with the local snapshot. Public providers can update files, so a newer download may be valid for a new analysis while differing from the snapshot.

| Source | Input location or retrieval |
| --- | --- |
| TabArena | Use `tabarena-score-inputs.zip` from the release. It contains the four unchanged publisher score exports and their checksum catalog. The provider's pinned path is `https://data.tabarena.ai/cache/artifacts/tabarena-2026-07-13/methods/{model}/results/model_results.parquet`. |
| TabRepo | Download [`configs.csv` for release 2023_11_14](https://tabrepo.s3.us-west-2.amazonaws.com/contexts/2023_11_14/configs.csv). Save it as `Output/tabrepo_configs.csv` for the commands below. The exact input hash is recorded in the [budget summary](evidence/budget_rank_identified/summary.json). |
| UCR | Use the [UCR archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) or the [classification archive mirror](https://www.timeseriesclassification.com/). The packaged `reproduce.py` uses the cohort in the [adaptive protocol](evidence/adaptive_ucr_verified/protocol.json) and verifies the raw ZIPs before fitting. |
| M4 and M5 | Use the [official M4 competition files](https://github.com/Mcompetitions/M4-methods/tree/master/Dataset) and the [M5 data deposit](https://doi.org/10.5281/zenodo.10203108). The committed scores support the manuscript replay without copying the original competition data. |
| PMLB | The [PMLB protocol](evidence/pmlb_policy_verified/protocol.json) pins the [public dataset collection](https://github.com/EpistasisLab/pmlb). |
| Regional portfolio returns | Use the [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) for the regional size/book-to-market and factor series. The committed records contain downstream evaluation scores. |
| Historical stock and ETF snapshots | The historical ingest uses the [Kaggle market archive](https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs) and Yahoo Finance data. The exact combined `master_stock_data_paper2_snapshot.csv` copies, features containing forward returns, and return-bearing CV work files remain local. Their checksums are in the inventory. The upstream downloads alone do not guarantee recovery of the identical historical snapshot. |

To rebuild the primary tabular rank records, extract the TabArena asset in the repository root and use the following commands. Choose fresh output directories.

```bash
python -m src.multitrial.panel_rank_audit --tabarena Output/tabarena_inputs --overlap reproduction/evidence/tabarena_policy_primary/summary.json --ucr reproduction/evidence/adaptive_ucr_verified/ledger.parquet --output Output/rebuilt_panel
python -m src.multitrial.budget_rank_audit --tabrepo Output/tabrepo_configs.csv --arena Output/tabarena_inputs --output Output/rebuilt_budget
```

For the raw UCR refit, extract the anonymous supplement and use its `REPRODUCE.txt`. Its refit command checks every raw input hash and compares the resulting validation/test ledger to the package.
An independent run from the published ZIP checked 94 raw input hashes and matched all 8,928 trial rows, 372 decision rows, and the equal-budget comparison. The [refit record](ucr-refit-verification.json) gives the exact release hash, command, and measured runtime.

## Historical computational checkpoints

Download the [release assets](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/tag/submission-3-reproduction-v1). Their sizes and SHA-256 values are in [release-assets.json](release-assets.json). Run `python -m reproduction.verify --assets PATH_TO_DOWNLOADED_FILES` to verify the ZIPs.

- `market-grid-checkpoints.zip` holds both universes' 7-, 15-, and 30-trial split summaries, the alternate in-sample slices, winner refits, and saved fold metrics. Extract it from the repository root to restore the original `data/<universe>/processed/` paths.
- `market-prediction-checkpoints.zip` holds the saved full-universe and ETF predictions keyed by date and ticker. These are model outputs. They do not contain the raw market-price rows or replace the return-bearing feature data required by the full pipeline.
- `tabarena-score-inputs.zip` supplies the published configuration-level score files needed for offline tabular search replay after download.
- `supplementary_evidence.zip` is the anonymous manuscript supplement. It includes the scripts, public evaluation records, tests, and TeX build assets.
- `exploratory-results.zip` preserves the M5 robustness and warning-grid runs and the selection-study replication and robustness runs. Its `index.json` points to identical files already published in the primary evidence or elsewhere in the ZIP. These checks are separate from the manuscript's primary evidence.

The [historical reports](legacy/) record run circumstances, flags, and the formulas used to export older results. Shared PNGs with identical bytes are stored once. Report paths referring to a local Windows profile were normalized for publication. The historical reports retain their original statuses, including failed or warning checks. The earlier [`35ac891` tree](https://github.com/Sourish-07/cross-sectional-equity-validation/tree/35ac8917d846830981472c15dc6102a40d6cc405) retains the pre-reorganization figures and scripts in Git history. The current branch is a continuation of that history.
