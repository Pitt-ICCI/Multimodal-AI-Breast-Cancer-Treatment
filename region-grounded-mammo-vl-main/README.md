# Region-Grounded Vision–Language Learning for Detection-Guided Mammographic Lesion Classification

**Zhengbo Zhou**, Jiren Li, Dooman Arefan, Margarita Zuley, and Shandong Wu

[Paper](https://arxiv.org/abs/2607.15615)

## Overview

Mammographic lesions often occupy only a small fraction of the image, so aligning text with the whole image can dilute features such as lesion shape and margin. We instead align clinical descriptors with the regions that contain the lesions.

Our approach has two stages:

1. **Region–text pretraining.** We align lesion-region features with structured clinical descriptors. Attribute-swapped descriptions serve as hard negatives, and a background suppression loss discourages alignment with unrelated tissue.
2. **Detection-guided classification.** We jointly train a lesion detector and a region–text classifier so the model can localize candidate lesions and classify them using regional evidence.

We evaluate the approach on **CBIS-DDSM** and **VinDr-Mammo** in in-domain, cross-dataset, and transfer-learning settings.

## Repository status

This draft includes a synthetic demo and reference utilities for the loss components, detection-guided scoring, and patient-level split validation. The original training pipeline, checkpoints, and benchmark splits are not included.

## Quick start

pip install -r requirements.txt
python -m mammo_vl demo
python -m unittest discover -s tests -v

The demo uses synthetic embeddings and does not reproduce the paper's results.

## Citation

If you use this work, please cite [arXiv:2607.15615](https://arxiv.org/abs/2607.15615).
