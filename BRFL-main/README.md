
# BRFL: Bias-Resilient Feature Learning for Robust Domain Adaptation in Mammography

[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--09569--5__37-blue)](https://doi.org/10.1007/978-3-032-09569-5_37)
[![Venue](https://img.shields.io/badge/AMAI%202025-LNCS%2016206-informational)](https://link.springer.com/book/10.1007/978-3-032-09569-5)
![Task](https://img.shields.io/badge/task-breast%20cancer%20diagnosis-red)

Official code for **"Bias-Resilient Feature Learning for Robust Domain Adaptation in Mammography"**, published in *Applications of Medical Artificial Intelligence* (AMAI 2025, Lecture Notes in Computer Science, vol. 16206), pp. 370-378.

**Authors:** Degan Hao, Dooman Arefan, Jun Luo, Margarita L. Zuley, Na Du, Shandong Wu
**Affiliation:** University of Pittsburgh (Intelligent Systems Program, Department of Radiology, and collaborating departments)
**Contact:** Shandong Wu (wus3@upmc.edu)

---

## Overview

Medical imaging datasets differ in scanner type, imaging protocol, and patient population. These **distribution shifts** can sharply reduce the performance of a deep learning model that was trained only on source data.

**BRFL** (Bias-Resilient Feature Learning) is a **supervised domain adaptation** method that follows a *"trust but verify"* strategy:

1. **Trust:** pretrain the model on the source dataset.
2. **Verify:** evaluate feature-label correlations on the target dataset to identify features that are potentially *domain-intrinsic* (dataset-dependent rather than disease-related).
3. **Adapt:** fine-tune the model by *swapping* those dataset-dependent features.

BRFL is evaluated on **breast cancer diagnosis** using **two real-world mammography datasets**. It outperforms conventional fine-tuning and dataset-merging baselines on target datasets with distribution shift.

```
 source data ──► [1] pretrain ──► [2] score feature-label correlation on target
                                         │
                                         ▼
                      flag potentially domain-intrinsic features
                                         │
                                         ▼
                      [3] fine-tune with dataset-dependent features swapped
                                         │
                                         ▼
                               robust target-domain model
```

> This README summarizes the method as described in the paper's abstract. See the paper for the full formulation, loss functions, and experimental details.

## Repository structure

<!-- Replace with the actual layout of the repository. Example: -->

```
BRFL/
├── README.md
├── requirements.txt        # Python dependencies
├── configs/                # experiment configurations
├── data/                   # dataset loaders / preprocessing (no patient data included)
├── models/                 # backbone and BRFL modules
├── train_source.py         # step 1: source pretraining
├── brfl_finetune.py        # steps 2-3: feature verification and swapping
├── evaluate.py             # metrics on target data
└── scripts/                # helper scripts
```

## Installation

```bash
git clone https://github.com/usernameoliver/BRFL.git
cd BRFL

# create an environment (example)
conda create -n brfl python=3.9 -y
conda activate brfl

pip install -r requirements.txt
```

<!-- Add exact Python / PyTorch / CUDA versions that you tested. -->

## Data

This repository **does not distribute any patient data.** You must obtain the mammography datasets yourself and comply with each dataset's license, data-use agreement, and privacy requirements.

| Dataset | Role | Access |
|---|---|---|
| _Source dataset_ | pretraining | <!-- name, link, or "in-house, not public" --> |
| _Target dataset_ | verification and fine-tuning | <!-- name, link, or "in-house, not public" --> |

The paper cites the Chinese Mammography Database (CMMD), available through The Cancer Imaging Archive, as a public mammography resource.

Expected data layout:

```
data/
├── source/
│   ├── images/
│   └── labels.csv
└── target/
    ├── images/
    └── labels.csv
```

<!-- Describe preprocessing: image size, normalization, train/val/test splits, label definition (e.g., benign vs. malignant). -->

## Usage

<!-- Replace the script names and flags below with the real ones. -->

**1. Pretrain on the source domain**

```bash
python train_source.py --config configs/source.yaml
```

**2-3. Verify features on the target domain and fine-tune with BRFL**

```bash
python brfl_finetune.py --config configs/brfl.yaml --checkpoint path/to/source_model.pth
```

**4. Evaluate**

```bash
python evaluate.py --config configs/brfl.yaml --checkpoint path/to/brfl_model.pth
```

### Baselines

The paper compares BRFL with:

- **Conventional fine-tuning** of the source-pretrained model on the target data
- **Dataset merging** (training on combined source and target data)

```bash
python train_source.py --config configs/finetune_baseline.yaml
python train_source.py --config configs/merge_baseline.yaml
```

## Results

<!-- Insert the main results table from the paper (e.g., AUC on each target dataset for BRFL vs. fine-tuning vs. merging), and a figure if you wish. -->

BRFL achieves better performance than conventional fine-tuning and dataset-merging baselines on target datasets with distribution shift. Please refer to the paper for quantitative results.

## Citation

If you use this code or find the paper useful, please cite:

```bibtex
@inproceedings{hao2026brfl,
  author    = {Hao, Degan and Arefan, Dooman and Luo, Jun and Zuley, Margarita L. and Du, Na and Wu, Shandong},
  title     = {Bias-Resilient Feature Learning for Robust Domain Adaptation in Mammography},
  booktitle = {Applications of Medical Artificial Intelligence (AMAI 2025)},
  editor    = {Wu, Shandong and Shabestari, Behrouz and Xing, Lei},
  series    = {Lecture Notes in Computer Science},
  volume    = {16206},
  pages     = {370--378},
  publisher = {Springer, Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-09569-5_37}
}
```

## Related work from the group

- D. Hao, D. Arefan, M. Zuley, W. Berg, S. Wu. *Adversarially Robust Feature Learning for Breast Cancer Diagnosis.* arXiv:2402.08768, 2024.

## License

<!-- Choose and add a LICENSE file (e.g., MIT, Apache-2.0, or a research-use license), then name it here. -->

## Acknowledgements

This work was supported in part by NIH (Other Transaction contract 1OT2OD037972-01 and grant 1R01EB032896), NSF (CICI: SIVD #2115082, and the NSF/NIH Smart Health and Biomedical Research in the Era of AI and Advanced Data Science program), an Amazon Machine Learning Research Award, and University of Pittsburgh Momentum Funds (Pittsburgh Center for AI Innovation in Medical Imaging). Computing used Bridges-2 at the Pittsburgh Supercomputing Center (ACCESS allocation MED200006) and the University of Pittsburgh Center for Research Computing and Data (H2P cluster). The views expressed are those of the authors and do not represent official policies of NIH or NSF.

## Disclaimer

This software is for **research use only.** It is not a medical device and must not be used for clinical decision-making.
