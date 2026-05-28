#!/usr/bin/env python3
"""Paint transport-only and DiffStar baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gplm.baselines import paint_baselines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-list", "--graph-list", default="test_graphs.txt")
    parser.add_argument("--fields", default="M_star,M_gas")
    parser.add_argument("--transport-dir", "--out-transport", default="outputs/painted_transport")
    parser.add_argument("--diffstar-dir", "--out-diffstar", default="outputs/painted_diffstar")
    parser.add_argument("--diffstar-json", default="")
    args = parser.parse_args()
    paint_baselines(
        args.target_list,
        [field.strip() for field in args.fields.split(",") if field.strip()],
        args.transport_dir,
        args.diffstar_dir,
        args.diffstar_json,
    )


if __name__ == "__main__":
    main()
