#!/usr/bin/env python3
"""Apply a trained GPLM checkpoint with stochastic diffusion sampling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gplm.inference_stochastic import apply_checkpoint_stochastic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/gplm.pt")
    parser.add_argument("--target-list", "--graph-list", default="test_graphs.txt")
    parser.add_argument("--out-dir", default="outputs_diffusion/painted_gplm")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    apply_checkpoint_stochastic(args.checkpoint, args.target_list, args.out_dir, args.device, args.seed)


if __name__ == "__main__":
    main()
