"""T90: Export key numbers to NUMBERS.json and LaTeX macros paper_numbers.tex.
Parses KEY NUMBERS from all verification reports in Output/<universe>/ and compiles
a unified lookup dictionary and macros file.
"""
import sys
import re
import json
import argparse
import datetime
from pathlib import Path
from typing import Dict, Any

from src.config import get_universe_config, MASTER_SEED
from src.reporting import save_report


def sanitize_macro_name(key: str) -> str:
    """Converts a key like 'pbo_n30' to 'PboNThirty' or valid LaTeX alpha-only macro."""
    parts = key.replace("-", "_").split("_")
    num_words = {
        "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
        "10": "Ten", "15": "Fifteen", "20": "Twenty", "30": "Thirty", "45": "FortyFive"
    }
    cleaned_parts = []
    for p in parts:
        if p in num_words:
            cleaned_parts.append(num_words[p])
        elif p.isdigit():
            cleaned_parts.append("Num" + p)
        else:
            cleaned_parts.append(p.capitalize())
    macro = "".join(cleaned_parts)
    return re.sub(r"[^a-zA-Z]", "", macro)


def run_t90(universe: str) -> None:
    started_at = datetime.datetime.now(datetime.timezone.utc)
    cfg = get_universe_config(universe)
    out_dir = cfg["output_dir"]

    all_numbers: Dict[str, Any] = {
        "universe": universe,
        "master_seed": MASTER_SEED,
        "export_timestamp": started_at.isoformat(),
    }

    # Scan all test report files in Output/<universe>/
    report_files = sorted(out_dir.glob("*.txt"))
    for rf in report_files:
        if rf.name.startswith("00_") or rf.name.startswith("T9") or rf.name.endswith("_NOTE.txt"):
            continue
        try:
            content = rf.read_text(encoding="utf-8")
        except Exception:
            continue

        if "KEY NUMBERS:" in content:
            after_key = content.split("KEY NUMBERS:")[1]
            lines = after_key.split("PRE-DECLARED CRITERION:")[0].strip().splitlines()
            for line in lines:
                if "=" in line:
                    k, v = [x.strip() for x in line.split("=", 1)]
                    try:
                        if "." in v or "e" in v.lower():
                            val = float(v)
                        else:
                            val = int(v)
                    except ValueError:
                        val = v
                    all_numbers[f"{rf.stem[:3]}_{k}"] = val

    # Save NUMBERS.json
    json_path = out_dir / "NUMBERS.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_numbers, f, indent=2, sort_keys=True)

    # Save paper_numbers.tex macros
    tex_path = out_dir / "paper_numbers.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated key paper numbers for manuscript inclusion\n")
        f.write(f"% Universe: {universe} | Generated: {started_at.isoformat()}\n\n")
        for k, v in sorted(all_numbers.items()):
            if k in ["universe", "export_timestamp"]:
                continue
            macro = sanitize_macro_name(f"{universe}_{k}")
            if isinstance(v, float):
                v_str = f"{v:.4f}"
            else:
                v_str = str(v)
            f.write(f"\\newcommand{{\\{macro}}}{{{v_str}}}\n")

    finished_at = datetime.datetime.now(datetime.timezone.utc)
    key_count = len(all_numbers)
    status = "PASS" if key_count >= 10 else "FAIL"

    body = f"""Numbers Export Summary:
Total extracted key numbers: {key_count}
Target JSON path: {json_path}
Target TeX macros path: {tex_path}

Sample exported numbers:
"""
    for k in list(all_numbers.keys())[:15]:
        body += f"  {k} = {all_numbers[k]}\n"

    save_report(
        test_id="T90",
        slug="numbers_export",
        universe=universe,
        command=f"python -m src.packaging.T90_numbers_export --universe {universe}",
        started_at=started_at,
        finished_at=finished_at,
        purpose="Export all extracted key empirical numbers to JSON and LaTeX macros for manuscript inclusion.",
        body=body,
        key_numbers={"total_exported_keys": key_count},
        criterion="NUMBERS.json and paper_numbers.tex generated with >= 10 keys",
        status=status,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["stellar", "etf"], default="etf")
    args = parser.parse_args()
    run_t90(args.universe)

