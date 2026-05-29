# Path Measures for Stochastic Galaxy Formation on Layered Halo Graphs

- This repository presents the training and inference workflow used in https://arxiv.org/pdf/2603.15128
- The layered halo graph organizes the merger histories of a main halo and its subhalos into a single, connected layered object, explicitly encoding spatial connections via host edges and causal connections through temporal edges.
- The graph bundle under `dataGraphs/` contains the TNG-derived layered graphs used by the training and test lists. To save space, these graphs may be stored as individual `.json.gz` files. The pipelines will run `decompress_data_graphs.sh` automatically to decompress them before usage. All graphs under `dataGraphs/` were constructed from the publicly available IllustrisTNG TNG50-1 data, which can be accessed at `www.tng-project.org/data`.

![Rank-1 layered halo graph](layered_graph_stereo3d_topology_rank1.png)

Rank-1 layered halo graph constructed from the TNG50-1 data.

Recent talk slides are available under the docs folder. For a quicker introduction, see [GPLM-AIDA2026.pdf](docs/GPLM-AIDA2026.pdf), a 15-minute talk for an astrophysics audience; [GPLM-NPhiS26](docs/GPLM-NPhiS26.pdf) is a 25-minute talk with more theoretical background.

For any questions, comments, and potential collaborations, please contact [yangdn_at_pmo.ac.cn].

---

A trained checkpoint is available:

- `checkpoints/gplm_host.pt`

The active learned fields in this export are

- `M_star`
- `M_gas`

## What Is Included

- `gplm/`
  core graph I/O, transport, feature construction, model, loss, training, and inference code
- `scripts/train.py`
  trains a GPLM checkpoint
- `scripts/apply.py`
  autoregressively rolls out a trained checkpoint on a graph list
- `scripts/apply_baselines.py`
  applies the deterministic transport-only baseline
- `scripts/plot_parity.py`
  generates parity summaries for baseline and GPLM outputs
- `scripts/plot_residuals_by_redshift_merged.py`
  generates the merged redshift-dependent residual summary figure
- `scripts/plot_residual_trajectory_fan.py`
  plots sampled-minus-mean residual trajectories together with a Brownian-growth reference envelope
- `scripts/make_splits.py`
  creates train/test graph lists from `dataGraphs/`
- `scripts/run_pipeline.sh`
  repaints the deterministic transport baseline and mean GPLM rollout from the shipped checkpoint, then generates parity and residual-redshift figures
- `scripts/run_pipeline_with_diffusion.sh`
  repaints stochastic sampled GPLM rollouts from the shipped checkpoint, then generates the residual-trajectory-fan figure
- `checkpoints/gplm.pt`
  shipped main checkpoint
- `dataGraphs/`
  layered graph inputs

## Data

The layered graphs under `dataGraphs/` are built from the publicly available
IllustrisTNG TNG50-1 simulation.

- `allgraphs.txt`
  full list of graph paths included in this export

If the graph bundle is stored as compressed `.json.gz` files, first run

```bash
bash decompress_data_graphs.sh
```

before using the training or plotting scripts.

Train/test lists are created by

```bash
python scripts/make_splits.py --data-root dataGraphs --out-dir .
```

which writes

- `train_paths.txt`
- `test_graphs.txt`

## Dependencies

The retained core workflow requires

- `numpy`
- `scipy`
- `matplotlib`
- `torch`
- `torch_geometric`

## Quick Start

If needed, decompress the graph bundle first:

```bash
bash decompress_data_graphs.sh
```

Generate train/test splits:

```bash
python scripts/make_splits.py --data-root dataGraphs --out-dir .
```

Apply the deterministic transport baseline:

```bash
python scripts/apply_baselines.py \
  --target-list test_graphs.txt \
  --fields M_star,M_gas \
  --transport-dir outputs/painted_transport \
  --diffstar-json ""
```

Apply the shipped GPLM checkpoint:

```bash
python scripts/apply.py \
  --checkpoint checkpoints/gplm.pt \
  --target-list test_graphs.txt \
  --out-dir outputs/painted_gplm \
  --device auto
```

Generate parity summaries:

```bash
python scripts/plot_parity.py \
  --truth-list test_graphs.txt \
  --fields M_star,M_gas \
  --out-csv outputs/parity_metrics.csv \
  --out-prefix outputs/parity \
  --model "transport:outputs/painted_transport:_transport.json" \
  --model "gplm:outputs/painted_gplm:_gplm.json"
```

Generate an example residual-trajectory fan figure from mean and stochastic
rollouts:

```bash
python scripts/plot_residual_trajectory_fan.py \
  --truth-list test_graphs.txt \
  --mean-dir outputs/painted_gplm \
  --sampled-dir outputs_diffusion/painted_gplm \
  --out outputs/residual_trajectory_fan.png \
  --out-csv outputs/residual_trajectory_fan.csv
```

## Wrapper Scripts

The retained wrapper scripts

- `scripts/run_pipeline.sh`
- `scripts/run_pipeline_with_diffusion.sh`

provide two checkpoint-based figure-generation paths for the active no-Diffstar
`M_star`/`M_gas` setup.

The default deterministic pipeline

```bash
bash scripts/run_pipeline.sh
```

automatically

- decompresses the graph bundle if needed,
- regenerates the train/test splits,
- repaints the deterministic transport baseline,
- repaints the mean GPLM rollout from `checkpoints/gplm.pt`,
- and generates parity plus redshift-dependent residual figures.

The stochastic diffusion pipeline

```bash
bash scripts/run_pipeline_with_diffusion.sh
```

automatically

- decompresses the graph bundle if needed,
- regenerates the train/test splits,
- repaints stochastic sampled GPLM rollouts from `checkpoints/gplm.pt`,
- and generates `outputs/residual_trajectory_fan.png` together with `outputs/residual_trajectory_fan.csv`.

If you want to retrain instead of repainting from the shipped checkpoint, use the lower-level `scripts/train.py` and `scripts/apply.py` entry points.

