# Gaussian PID for DCE-MRI and Mammography Fusion

Code for our paper, accepted at **SPIE Medical Imaging 2027**:

> A. K. S. K. Nandiraju, D. Arefan, J. H. Sumkin, and S. Wu, "Explainable Design of Multimodal Fusion through Information-Decomposition for Breast Cancer Recurrence Prediction using DCE-MRI and Mammography," *Proc. SPIE Medical Imaging 2027* (2027).

```bibtex
@inproceedings{nandiraju2027explainable,
  author    = {Nandiraju, Abhay Kumara Sri Krishna and Arefan, Dooman and Sumkin, Jules H. and Wu, Shandong},
  title     = {Explainable Design of Multimodal Fusion through Information-Decomposition for Breast Cancer Recurrence Prediction using {DCE-MRI} and Mammography},
  booktitle = {Medical Imaging 2027},
  series    = {Proc. SPIE},
  year      = {2027}
}
```

## Overview

Gaussian partial information decomposition (GPID) splits the information that DCE-MRI and mammography features carry about breast cancer recurrence into four parts:

- **Redundancy:** available from either modality
- **Unique MRI** and **unique mammography:** available from only one modality
- **Synergy:** available only from the two modalities together

The decomposition is then used to guide the design of a fusion model with shared and modality-specific latent pathways, which is compared with six other fusion strategies.

## Structure

```
gpid/
  gpid.py         PCA, Gaussian copula, Gaussian mutual information, bias correction, MMI PID
  run_gpid.py     GPID with and without bias correction
fusion/
  models.py       shared encoder, six fusion strategies, PID-inspired model
  losses.py       focal, InfoNCE and disentanglement losses
  train.py        five-fold cross-validation
```

## Requirements

Python 3 with NumPy, SciPy, PyTorch and scikit-learn.

## GPID

```bash
cd gpid
python run_gpid.py --mri mri_features.npy --mammo mammo_features.npy --labels labels.npy --k 30
```

| Argument | Shape | Content |
|---|---|---|
| `--mri` | (N, d_mri) | MRI features, one vector per patient |
| `--mammo` | (N, d_mammo) | mammography features, one vector per patient |
| `--labels` | (N,) | binary outcome (0/1) |

Each modality is reduced to `k` principal components and copula-normalised. Gaussian mutual information is then computed for MRI, mammography, and both combined. Each term is bias-corrected following Venkatesh et al. (NeurIPS 2023), and the atoms are computed with the minimum-mutual-information (MMI) definition. The script prints the atoms with and without bias correction. Without correction, the finite-sample bias of the joint term is assigned to synergy.

## Fusion experiments

```bash
cd fusion
python train.py --model pid --mri mri.npy --mammo mammo.npy --labels labels.npy
```

| `--model` | Fusion strategy |
|---|---|
| `concat` | Balanced concatenation |
| `scalar` | Scalar weighting |
| `mlb` | Low-rank bilinear pooling |
| `se` | Squeeze-and-excitation attention |
| `film` | FiLM conditioning |
| `cross_attention` | Cross-attention with full concatenation |
| `pid` | PID-inspired fusion (shared and modality-specific pathways) |

| Argument | Shape | Content |
|---|---|---|
| `--mri` | (N, 8, 4096) | DINOv3 embeddings of the pre-contrast phase, three post-contrast phases, and four kinetic maps (PE, TTP, WIS, WOS), in this order |
| `--mammo` | (N, 4096) | DINOv3 mammography embedding (mean over views) |
| `--labels` | (N,) | binary outcome (0/1) |

The defaults are the settings used in the paper: AdamW (learning rate 1e-4, weight decay 1e-3), batch size 32, cosine schedule, up to 200 epochs, focal loss, and early stopping on validation AUC. The script prints the validation AUC of each fold and the mean ± SD.

Patient data and extracted features are not included.
