"""Run first after downloading: shows which variables resolved and their value codes.

    python -m src.schema_check
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src.load import find_micro_file, read_raw, resolve


def main():
    path = find_micro_file()
    df = read_raw(path)
    print(f"{path}: {len(df):,} rows x {df.shape[1]} columns\n")
    for title, cand in [("CORE VARIABLES", cfg.VAR_CANDIDATES), ("BARRIER ITEMS", cfg.BARRIER_CANDIDATES)]:
        print(title)
        for k, raw in resolve(df, cand).items():
            flag = "REQUIRED " if k in cfg.REQUIRED else ""
            if raw is None:
                print(f"  [MISSING] {flag}{k:18s} tried {cand[k]}")
            else:
                vc = df[raw].value_counts(dropna=False).head(6).to_dict()
                print(f"  [ok]      {k:18s} <- {raw:16s} values: {vc}")
        print()
    print("Check that yes/no items use 1=yes, 2=no and female uses 1=female; edit config.py if not.")


if __name__ == "__main__":
    main()
