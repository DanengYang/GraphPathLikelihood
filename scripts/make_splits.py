#!/usr/bin/env python3
"""Create even/odd train/test graph lists."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gplm.graph import write_default_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataGraphs")
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()
    write_default_splits(args.data_root, args.out_dir)
    print("[make_splits] wrote train_paths.txt, test_graphs.txt, allgraphs.txt")


if __name__ == "__main__":
    main()
