#!/usr/bin/env python3
"""Train the clean GPLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gplm.trainer import TrainConfig, train_from_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", default="train_paths.txt")
    parser.add_argument("--diffstar-json", default="")
    parser.add_argument("--out", default="checkpoints/gplm.pt")
    parser.add_argument("--fields", default="M_star,M_gas")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-layers", type=int, default=6)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--message-layers", type=int, default=5)
    parser.add_argument("--mlp-hidden", type=int, default=192)
    parser.add_argument("--mlp-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--mass-log-eps", type=float, default=0.1)
    parser.add_argument("--diagonal-covariance", action="store_true")
    parser.add_argument("--mstar-lowmass-boost", type=float, default=0.0)
    parser.add_argument("--mstar-highmass-weight", type=float, default=1.0)
    parser.add_argument("--lr-decay-epoch-1", type=int, default=400)
    parser.add_argument("--lr-decay-epoch-2", type=int, default=750)
    parser.add_argument("--lr-decay-gamma", type=float, default=0.5)
    parser.add_argument("--ablate-host-edges", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        fields=[field.strip() for field in args.fields.split(",") if field.strip()],
        epochs=args.epochs,
        batch_size=args.batch_size,
        window_layers=args.window_layers,
        window_stride=args.window_stride,
        lr=args.lr,
        device=args.device,
        hidden_dim=args.hidden_dim,
        message_layers=args.message_layers,
        mlp_hidden=args.mlp_hidden,
        mlp_layers=args.mlp_layers,
        dropout=args.dropout,
        mass_log_eps=args.mass_log_eps,
        full_covariance=not args.diagonal_covariance,
        mstar_lowmass_boost=args.mstar_lowmass_boost,
        mstar_highmass_weight=args.mstar_highmass_weight,
        lr_decay_epoch_1=args.lr_decay_epoch_1,
        lr_decay_epoch_2=args.lr_decay_epoch_2,
        lr_decay_gamma=args.lr_decay_gamma,
        ablate_host_edges=bool(args.ablate_host_edges),
        seed=args.seed,
    )
    diffstar_json = args.diffstar_json.strip() or None
    metrics = train_from_files(args.train_list, diffstar_json, config, args.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
