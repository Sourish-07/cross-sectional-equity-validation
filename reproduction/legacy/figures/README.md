# Archived finance figures

Use the [report-backed market figures](../../market-figures/) for the measured historical results. The PNGs here preserve the earlier outputs. Their names and embedded captions reflect the earlier plotting code.

| Archived figure | Provenance |
| --- | --- |
| `fold_scatter.png` | The earlier parser expected a pipe-delimited T10 table. The saved T10 reports use whitespace-delimited tables, so the plot used its synthetic fallback |
| `fold_null_hist.png` | The observed fold score comes from the report. The plotted null histograms use generated binomial draws. The actual reports give measured quantiles from permutation, circular shift, and stationary bootstrap |
| `pbo_vs_r.png` | The earlier plot combines a formula, an annotated overall value, and artificial scatter points. The points are illustrative |
| `multitrial_scatter.png` | Earlier split visualization with an input-reading fallback. Full-stock archived sidecar counts differ from the recomputed count at seven trials. Use the saved grids and [recomputed PBO table](../../market-figures/stellar/grid_pbo.csv) |
| `fold_sizes.png` | Illustrative proportional counts generated from a total row count |
| `block_pbo.png` | The earlier parser expected a pipe-delimited T31 table. The saved T31 reports use whitespace-delimited tables, so the plot used its synthetic fallback |
| `r_sensitivity.png`, `common_factor.png` | Illustrated by curves defined in the plotting scripts. See the separately recorded T28 and T32 diagnostics in the [full-stock](../stellar/) and [ETF](../stellar_etf/) reports for the actual simulation records |

The [Submission 3 figures](../../../paper/submission-3/) are generated independently from the benchmark evidence and are traced in the [paper evidence map](../../paper-lineage.md).
