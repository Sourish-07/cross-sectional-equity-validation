# Historical market results from saved reports and grids

| Universe | Figure | Plotted inputs |
| --- | --- | --- |
| Full-stock | [Historical diagnostics](stellar/market_diagnostics.png) | [Folds](stellar/folds.csv), [null quantiles](stellar/null_quantiles.csv), [blocks](stellar/blocks.csv), [split PBO](stellar/grid_pbo.csv) |
| ETF | [Historical diagnostics](etf/market_diagnostics.png) | [Folds](etf/folds.csv), [null quantiles](etf/null_quantiles.csv), [blocks](etf/blocks.csv), [split PBO](etf/grid_pbo.csv) |

Run the report-backed builder from the extension checkout. It reads each universe's T10, T12, T13 and T31 reports, and computes T22's below-median winner statistic from the 45 released Parquets at each budget. It uses the reported null quantiles because the historical reports save summaries of the draws.

```bash
python -m reproduction.build_market_figures --output Output/rebuilt-market-figures
```

The seven-trial full-stock archive contains **4/45** below-median winners under the preserved T22 implementation. The earlier [T22 report](../legacy/stellar/T22_multitrial_pbo.txt) and [scatter sidecar](../legacy/figures/multitrial_scatter_SOURCE.txt) record **5/45**. The current seven-trial grid agrees with its corresponding 30-trial subset at the recorded Sharpe precision. The cause of the difference from the older report remains unverified. Both values are retained in the CSV. The other five universe–budget combinations agree with the corresponding reported PBO to the report's precision.

Both [full-stock](../legacy/stellar/T08_portfolio_checks.txt) and [ETF](../legacy/stellar_etf/T08_portfolio_checks.txt) historical portfolio checks returned FAIL. The full-stock run exceeded the daily neutrality tolerance by about 0.041 in absolute daily net weight. The ETF maximum was about 0.0000054 against a tolerance of 0.000001. Both runs also exceeded the Sharpe implementation agreement tolerance. Interpret these as retrospective diagnostics. The [archived figures](../legacy/figures/) record which earlier visuals used illustrative values. The [paper evidence map](../paper-lineage.md) explains the separate evidence that supports Submission 3.
