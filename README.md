# VIVALDy

**Hybrid Generative Reduced-Order Model for Turbulent Flows Applied to Vortex-Induced Vibrations**

This repository contains the inference and training code accompanying the publication:

> N. Tonioni, L. Agostini, F. Kerherve, L. Cordier, R. Vinuesa,
> *VIVALDy: A Hybrid Generative Reduced-Order Model for Turbulent Flows, Applied to Vortex-Induced Vibrations*,
> arXiv:2509.24965 (2025).

```bibtex
@article{tonioni2025vivaldy,
  title={VIVALDy: A Hybrid Generative Reduced-Order Model for Turbulent Flows, Applied to Vortex-Induced Vibrations},
  author={Tonioni, Niccol{\`o} and Agostini, Lionel and Kerherv{\'e}, Franck and Cordier, Laurent and Vinuesa, Ricardo},
  journal={arXiv preprint arXiv:2509.24965},
  year={2025}
}
```

---

## Overview

VIVALDy is a two-stage generative pipeline for time-resolved reconstruction of turbulent flow fields around a cylinder undergoing vortex-induced vibrations (VIV):

```
Cylinder displacement signal  ──►  Bidirectional Transformer  ──►  Latent trajectory
                                                                          │
                                                                          ▼
                                                            Masked VAE-GAN decoder
                                                                          │
                                                                          ▼
                                                            Reconstructed flow field
```

**Stage 1 — Transformer.** A bidirectional GPT-like model maps the measured cylinder
displacement signal to the time-resolved latent trajectory of the flow.

**Stage 2 — Masked VAE-GAN decoder.** The latent trajectory is decoded into full
two-component PIV velocity fields using the generator of a masked variational
adversarial autoencoder trained with sparsity-invariant convolutions.

---

## Repository structure

```
Main/
├── configs/
│   └── run.yaml                  ← single configuration file (edit this)
├── pretrained_models/
│   ├── checkpoints_autoencoder/  ← pretrained VAE-GAN weights
│   └── checkpoints_transformer/  ← pretrained transformer weights
├── src/
│   ├── data/                     ← dataset classes
│   ├── models/                   ← model architectures (do not modify)
│   ├── post/                     ← inference / postprocessing modules
│   ├── trainers/                 ← training loops
│   └── utils/                    ← scaling and collation utilities
├── generate_data.py              ← inference entry point
├── train_maskGanVae.py           ← VAE-GAN training entry point
├── train_maskVae.py              ← plain VAE training entry point
├── train_transformer.py          ← transformer training entry point
└── requirements.txt
```

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd Main

# 2. Create a virtual environment (Python 3.10 recommended)
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **GPU note.** The default `requirements.txt` targets CUDA 12.
> For other CUDA versions see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)
> and adjust the `torch` index URL accordingly.

---

## Data availability

The experimental PIV dataset used in this work is publicly available:

> F. Kerherve,
> *Replication data for "Time-resolved flow velocity snapshots of an elastically-mounted
> oscillating cylinder experiencing vortex-induced vibrations"* (2026),
> Recherche Data Gouv, V1.
> [https://doi.org/10.57745/HPA87O](https://doi.org/10.57745/HPA87O)

The dataset provides:

- Two-component PIV velocity fields (`velocities`, `mask`) in `.npz` format,
  split into `train/` and `test/` sub-directories.
- Cylinder displacement signals and pre-processed transformer input files
  (`y_cyl`, `latents`, `scaler_*.npz`) required by Stage 1.

---

## Quick start — inference

1. **Edit `configs/run.yaml`** — set all `paths.*` entries to match your local
   filesystem.  No other file needs to be changed.

2. **Run the full pipeline:**

   ```bash
   python generate_data.py --config configs/run.yaml --stage all
   ```

3. **Run individual stages:**

   ```bash
   # Stage 1 only — generates trajectories/*.npz
   python generate_data.py --config configs/run.yaml --stage transformer

   # Stage 2 only — reads existing trajectories/*.npz and writes flow_data/
   python generate_data.py --config configs/run.yaml --stage decoder
   ```

Results are written to `paths.save_directory/results/` with sub-directories
`trajectories/`, `plots_traj/`, `flow_data/`, and `plots_flow/`.

---

## Training from scratch

Training scripts read all hyperparameters from the same `configs/run.yaml`.

```bash
# Train the Masked VAE-GAN (Stage 2 model)
python train_maskGanVae.py --config configs/run.yaml

# Train the bidirectional transformer (Stage 1 model)
python train_transformer.py --config configs/run.yaml
```

Training progress is logged to TensorBoard:

```bash
tensorboard --logdir pretrained_models/
```

---

## Configuration reference

All tunable parameters live in [`configs/run.yaml`](configs/run.yaml).
Each field is annotated with its physical meaning, units, and expected range.
Key sections:

| Section | Purpose |
|---|---|
| `paths` | File-system locations (dataset, results, checkpoints) |
| `transformer` | Architecture hyper-parameters of the Stage 1 model |
| `vae_gan` | Architecture hyper-parameters of the Stage 2 generator |
| `physics` | Experimental parameters (frequencies, geometry) |
| `decoder` | Spatial crop and feature-map sizes for the CNN decoder |
| `training` | Epochs, batch size, learning-rate schedules |
| `loss` | Adversarial weight `lambda_adv`, beta-VAE schedule |

---

## Citation

If you use this code or the associated dataset, please cite:

```bibtex
@article{tonioni2025vivaldy,
  title={VIVALDy: A Hybrid Generative Reduced-Order Model for Turbulent Flows, Applied to Vortex-Induced Vibrations},
  author={Tonioni, Niccol{\`o} and Agostini, Lionel and Kerherv{\'e}, Franck and Cordier, Laurent and Vinuesa, Ricardo},
  journal={arXiv preprint arXiv:2509.24965},
  year={2025}
}
```

And the dataset:

> F. Kerherve, *Replication data for "Time-resolved flow velocity snapshots of an
> elastically-mounted oscillating cylinder experiencing vortex-induced vibrations"* (2026),
> Recherche Data Gouv, V1. https://doi.org/10.57745/HPA87O
