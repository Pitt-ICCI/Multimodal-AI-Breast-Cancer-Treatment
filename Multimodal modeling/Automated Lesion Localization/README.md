# SPIE CEM lesion ROI localization

Research code for *Automated and Annotation-Free Localization of Lesions in Mammography Using Clinical Descriptors* by Zhiwei Gong, Dooman Arefan, Wendie A. Berg, and Shandong Wu. The MATLAB code localizes lesion ROIs from clinical descriptors and LIBRA masks. The Python code compares paired CC/MLO full images and lesion patches for malignant-versus-benign classification. [Proceedings record](https://jglobal.jst.go.jp/en/detail?JGLOBAL_ID=202602276792897526)

## Install

MATLAB requires Image Processing Toolbox. The Python package supports Python 3.10 or newer. The first training run may download ImageNet weights through `timm`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Prepare input and extract ROIs

Supply a private CSV of matched LE/DES DICOM images, the LE LIBRA mask for each view, and lesion clock hour, nipple distance, and size. Confirm that exposures share a pixel coordinate system. Apply the same patient-level fold assignment and case labels to all four classification arms. See the full schemas and required pairing checks. [Data formats](docs/data.md)

```matlab
addpath('matlab')
export_inputs('/path/to/roi_source.csv', '/path/to/new_roi_output', 0.2)
```

The MATLAB exporter writes four ROI images per case, a patch manifest, and crop geometry per view. The classification entry point consumes full-image PNGs from the prepared study inventory. It converts PNGs to RGB and resizes them to 224 × 224. The original DICOM-to-full-PNG conversion has incomplete provenance.

## Table 1 experiments

Use one classification manifest with explicit CC/MLO pairs for all four experiments. The shared ImageNet DeiT-Tiny encodes each view independently, and the head concatenates the two embeddings before binary classification. The default paper schedule uses 30 epochs, learning rate `1e-4`, batch size 32, horizontal flips, ±10° training rotation, and ImageNet normalization. Full-image and ROI optimizer profiles come from the recovered candidate sources. [Configuration](src/spie_cem_roi/paper_config.json)

| Table 1 input | `--experiment` | Paper AUC ± SD |
| --- | --- | --- |
| LE full image | `le_full` | 0.62 ± 0.08 |
| LE lesion patch | `le_roi` | 0.75 ± 0.05 |
| DES full image | `des_full` | 0.64 ± 0.05 |
| DES lesion patch | `des_roi` | 0.77 ± 0.09 |

This release trains on four folds and scores the held-out fold once using the saved final checkpoint. The original Table 1 results remain unverified with the release. The archive has evidence of row-wise splitting, same-fold checkpoint selection, and ViT-Base checkpoints for the full images. The release uses the documented DeiT setup, checks explicit patient-wise assignments, and reports held-out AUROC.

```bash
spie-cem-roi validate --manifest /path/to/private/cases.csv

for experiment in le_full le_roi des_full des_roi; do
  spie-cem-roi cross-validate --manifest /path/to/private/cases.csv \
    --experiment "$experiment" --output-dir /path/to/runs --device cuda
done
```

For batch jobs, use `--fold 1` through `--fold 5` to train one fold per job. Use `summarize` on the completed experiment directory to report the arithmetic mean and population SD of its five held-out AUROCs. The file paths and fold membership in the private manifest must agree across jobs. Run production jobs through the cluster scheduler and stage heavy inputs and outputs to its node-local working storage.

```bash
spie-cem-roi summarize --run-dir /path/to/runs/des_roi

spie-cem-roi evaluate --manifest /path/to/private/cases.csv \
  --experiment des_roi --fold 1 --checkpoint /path/to/runs/des_roi/fold_1/model.pt \
  --device cuda
```

## Repository layout

| Path | Contents |
| --- | --- |
| [`matlab/`](matlab/) | Geometry and paired patch export |
| [`src/spie_cem_roi/`](src/spie_cem_roi/) | Dataset, model, training, evaluation, and Table 1 settings |
| [`docs/data.md`](docs/data.md) | Private input and output schemas |

## Citation

Use the paper citation in [CITATION.cff](CITATION.cff) when citing this work.
