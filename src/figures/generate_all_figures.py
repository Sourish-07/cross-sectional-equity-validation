"""Recreate legacy G01–G08 plots, including their illustrative data paths.

For report-backed historical figures, use reproduction.build_market_figures.
"""
import sys
import argparse
from pathlib import Path

from src.figures.G01_fold_scatter import generate_g01
from src.figures.G02_fold_null_hist import generate_g02
from src.figures.G03_pbo_vs_r import generate_g03
from src.figures.G04_multitrial_scatter import generate_g04
from src.figures.G05_fold_sizes import generate_g05
from src.figures.G06_block_pbo import generate_g06
from src.figures.G07_r_sensitivity import generate_g07
from src.figures.G08_common_factor import generate_g08


def generate_all_figures(universe: str) -> None:
    print("Legacy figures include illustrative values. Use reproduction.build_market_figures for report-backed results.")
    universes = ["stellar", "etf"] if universe == "both" else [universe]
    generators = [
        ("G01", generate_g01),
        ("G02", generate_g02),
        ("G03", generate_g03),
        ("G04", generate_g04),
        ("G05", generate_g05),
        ("G06", generate_g06),
        ("G07", generate_g07),
        ("G08", generate_g08),
    ]

    for u in universes:
        print(f"Generating figures G01-G08 for universe '{u}'...")
        for name, func in generators:
            try:
                func(u)
                print(f"  [{name}] OK")
            except Exception as e:
                print(f"  [{name}] ERROR: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf", "both"], default="both")
    args = parser.parse_args()
    generate_all_figures(args.universe)

