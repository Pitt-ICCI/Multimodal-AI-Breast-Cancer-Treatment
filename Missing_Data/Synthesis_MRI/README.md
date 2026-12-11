# Anatomy-Aware Synthesis of Post-Contrast Breast MRI from Pre-Contrast Images

A clean PyTorch adaptation of Pix2PixHD-bpe with **one-channel, precontrast-only
inference**. The generator takes one precontrast slice and predicts one synthetic
postcontrast slice. Masks and acquired postcontrast images are never inference
inputs. No images, patient data, manifests, logs or trained weights are included.

**Checkpoint compatibility:** the inspected source model used two input channels
(precontrast plus a mask). This release changes training and inference to one channel.
Its original two-channel checkpoints cannot be loaded unchanged. Train a new model
with this release. No zero-mask workaround or silent weight conversion is provided.
See [source and implementation differences](NOTICE.md).

## Install

Python 3.10 or newer is required. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For a CUDA installation, select the appropriate PyTorch build using the
[official installation instructions](https://pytorch.org/get-started/locally/).
CPU works for tests; full-resolution training benefits from a GPU.

## Inference: only precontrast images

Provide a compatible trained checkpoint and either one precontrast PNG or a folder
containing only precontrast PNGs:

```bash
breast-mri-infer \
  --checkpoint /path/to/private/run/generator_epoch_100.pt \
  --input /path/to/private/precontrast \
  --output /path/to/private/predictions \
  --device cpu
```

- Images must be standalone 8-bit grayscale PNGs (mode `L`) with the checkpoint's
  square dimensions: 512 × 512 by default. Side-by-side pre/post pairs are rejected.
- Pixel values are divided by 255, matching the inspected source input scale.
  No cropping, resizing, contrast stretching or intensity windowing is implicit.
- DICOM, NIfTI, RGB, and 16-bit images need your own documented preprocessing.
- `--input` is the only image-input argument. There are no mask, target, label or
  dataset-root arguments, and inference never imports the training dataset module.
- The checkpoint supplies architecture and size. It is loaded strictly using
  `torch.load(..., weights_only=True)`; only this release's checkpoint format is accepted.
- Predictions use fixed clipping to [0, 1], then scaling to 8-bit PNG. No acquired
  postcontrast reference is consulted for display normalization or generation.
- Outputs are named `<input_stem>_synthetic.png`. Existing output files are never
  overwritten. Input filenames are retained in output names; keep private outputs
  outside this repository. A directory input is nonrecursive.
- `auto` selects CUDA when available, otherwise CPU. `mps` can be requested on a
  supported Mac but has not been validated for scientific equivalence.

Image loading cannot determine whether a supplied file is biologically precontrast;
the caller must supply the appropriate series. Runtime validation enforces the
single-image, single-channel contract.

## Training

Training uses paired precontrast/postcontrast slices. Prepare a **private** CSV
manifest with these columns (no manifest is bundled):

```text
patient_id,precontrast,postcontrast
```

Paths can be absolute or relative to the manifest's directory. Each row represents
one slice; patient IDs group slices for partition checks. Pre/post slices must already
be registered, aligned, and identically preprocessed. Images must meet the same PNG
and dimension requirements as inference. Duplicate precontrast paths are rejected.

```bash
breast-mri-train \
  --config configs/train.json \
  --manifest /path/to/private/train.csv \
  --validation-manifest /path/to/private/validation.csv \
  --output /path/to/private/new_run \
  --device cuda
```

The validation manifest is optional. When supplied, shared patients and image paths
between training and validation are rejected. For five-fold evaluation, create five
patient-disjoint partitions externally and train a fresh model for each fold. Keep
held-out test folds out of tuning. This release does not invent cohort splits or
reproduce published metrics.

The provided settings use 100 epochs, Adam and source-style adversarial/feature
matching losses. **Final experimental loss weights are not known.** Defaults are
starting values, not a manuscript configuration. Optional `lambda_l1`, `lambda_tumor`,
`lambda_bpe`, and `lambda_breast` settings are documented in
[training details](docs/training.md). Enabling a region weight requires its private
mask column. Masks weight training losses; they are never concatenated to inputs.

Each epoch writes a generator checkpoint and aggregate losses to the private output
folder. Checkpoints contain architecture, epoch, preprocessing identifier and weights;
no images, filenames, patient IDs, or manifests. Checkpoints still must remain private
and are excluded from the repository. Optimizer resume is not implemented.

## Verify and prepare an upload

```bash
python -m pytest
python scripts/audit_release.py
python scripts/make_release.py --output ../breast-mri-precontrast-only.zip
```

Tests create tiny synthetic inputs and temporary random-weight checkpoints outside
the repository; no test image or data file is committed. The release packager uses an
explicit file allowlist and refuses unknown files or symlinks. It excludes `.git`,
Python caches and build metadata. The GitHub Actions workflow runs tests and the
release audit. Publish the generated ZIP contents or initialize a Git repository:

```bash
git init -b main
git add .
git status --short
```

The folder has not been uploaded or connected to a remote. The MIT license is
retained from the supplied source. This is research software, with no trained-model
performance or clinical validation claimed.
