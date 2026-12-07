# Identifying Test-Loss Order from Ranks on Overlapping Search Grids

This is the research extension of the original cross-sectional equity preprint. Start with the [current manuscript](paper/submission-3/main.pdf) and its [LaTeX source](paper/submission-3/main.tex). The original preprint remains on the [`main` branch](https://github.com/Sourish-07/cross-sectional-equity-validation/tree/main).

## What the paper establishes

Two winner ranks from different search grids can leave the direction of the test-loss difference unresolved. The paper gives an exact certificate for the loss orderings consistent with the two ranks, their reporting precision, and the overlap between candidate sets. In the high-overlap TabArena replay, adding the shared-candidate count settled 87 of 141 comparisons with different winners, up from 11 when only ranks and winner memberships were available. Rounding the ranks to five percentage points reduced that to 52. These are descriptive counts from the recorded search pairs. On UCR, both strict loss orderings remained compatible with 37 of 55 distinct-winner comparisons. Common-reference ranks preserve ordering within an evaluation fold. The dataset-level aggregation analysis separately checks whether that ordering survives averaging.

## Reproduce the manuscript

Use Python 3.13 from the repository root.

```bash
python -m pip install -r requirements-paper.txt pytest==9.2.0
python -m pytest -q tests --ignore=tests/test_suite.py
python -m reproduction.verify
python -m reproduction.verify_panel_integer
```

The verification command checks the SHA-256 of the 56 saved inputs and rebuilds the manuscript numbers and figures under `Output/reproduced-submission-3/`. The independent integer solver checks the loss orderings on all 937 records with distinct winners. Both checks run from the committed records without downloading datasets or refitting models.

The [paper directory](paper/submission-3/) includes the bibliography, figure PDFs, generated values, and the TMLR template. Run `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` twice in that directory to compile it. The [release](https://github.com/Sourish-07/cross-sectional-equity-validation/releases/tag/submission-3-reproduction-v1) also provides a self-contained anonymous supplement.

## Find the evidence

| Path | Contents |
| --- | --- |
| [`paper/submission-3/`](paper/submission-3/) | Current PDF, LaTeX, bibliography, figures, and template |
| [Paper evidence by PDF page](reproduction/paper-lineage.md) | Every table and figure linked to its records, generator, and interpretation |
| [`reproduction/README.md`](reproduction/README.md) | Dataset provenance, checkpoint contents, and rerun commands |
| [`reproduction/evidence/`](reproduction/evidence/) | Protocols, trial ledgers, rank records, score tables, and summary files |
| [`reproduction/legacy/`](reproduction/legacy/) | Earlier backtest diagnostics and figures that provide context for the extension |
| [Full-stock and ETF results](data/README.md) | Saved Parquet checkpoints, prediction downloads, reports, figures, and their source files |
| [Historical research archive](reproduction/stellar-archive.md) | Full local-tree inventory, additional run outputs, older code, and upstream input locations |
| [Publication follow-up audit](reproduction/preservation-audit.md) | Recovered prediction data, run logs, a portfolio-weight replay, and exact local-source hashes |
| [`src/multitrial/`](src/multitrial/) | Rank certificate, split-level audit, and experiment runners |
| [`tests/`](tests/) | Logic checks, empirical replay checks, and historical pipeline tests |

The historical numerical reports record the results of their original runs. Their failure flags remain visible. The current manuscript's headline findings come from the TabArena and UCR rank records. The [reproduction guide](reproduction/README.md) explains how to recover the historical run outputs and which source files require local copies.
