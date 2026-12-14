"""Additional offline evaluation. Requires a separate lab environment.
Requires the local scripts, three recording datasets and checkpoint 050000.
Never starts hardware or alters the previous comparison.
"""
import argparse
import os
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
lab_scripts = Path(os.environ.get("SO101_LAB_SCRIPTS", ROOT / "scripts"))
if not (lab_scripts / "compare_act_sheep.py").is_file():
    raise SystemExit("Raw-data evaluation requires external compare_act_sheep.py. For the included CSVs run python paper/reproduce.py.")
sys.path.insert(0, str(lab_scripts))
import compare_act_sheep as cmp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Seed the run from the matched checkpoint comparison.")
    opts = parser.parse_args()
    cmp.OUT = HERE / "final_windows.csv"
    if cmp.OUT.exists():
        raise SystemExit("Already present. Choose a fresh output location for a new evaluation.")
    cmp.STEPS = (50000,)
    cmp.DATASETS["sheep_v1"] = list(range(50))
    partial = cmp.OUT.with_suffix(".partial.csv")
    if opts.reuse and not partial.exists():
        src = HERE / "checkpoint_comparison.csv"
        with src.open(encoding="utf-8") as rf, partial.open("x", encoding="utf-8", newline="") as wf:
            reader = csv.DictReader(rf)
            wr = csv.DictWriter(wf, fieldnames=reader.fieldnames)
            wr.writeheader()
            wr.writerows(r for r in reader if int(r["step"]) == 50000)
    cmp.evaluate(resume=True)


if __name__ == "__main__":
    main()
