#!/usr/bin/env python3
"""Apply a trained clean GPLM checkpoint autoregressively."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gplm.inference import apply_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/gplm.pt")
    parser.add_argument("--target-list", "--graph-list", default="test_graphs.txt")
    parser.add_argument("--out-dir", default="outputs/painted_gplm")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    apply_checkpoint(args.checkpoint, args.target_list, args.out_dir, args.device)


if __name__ == "__main__":
    main()
