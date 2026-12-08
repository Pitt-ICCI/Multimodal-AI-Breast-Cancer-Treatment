# VIC-Adaptor

VIC-Adaptor is an unsupervised domain adaptation method for distinguishing false recalls from normal cases in contrast-enhanced mammography (CEM). This implementation accompanies *An Unsupervised Domain Adaptation Method to Enhance Diagnostic Model Resilience on Heterogeneous Medical Imaging Data* by Zhiwei Gong, Dooman Arefan, Wendie A. Berg, and Shandong Wu. [Paper](https://doi.org/10.1109/TPS-ISA67132.2025.00066)

## Method

A shared ImageNet-pretrained DeiT encodes the CC and MLO views of the same breast. The two view features are concatenated, and a classifier computes cross-entropy on labeled source cases. Independent source and target MLP projectors followed by batch normalization map the two domains into the space used by VICFAL. Both domains contribute to VICFAL. The target adaptation manifest contains image pairs without labels.

The training objective is `CE + λ(αI + βV + γC)`. `I` averages the squared Euclidean distances across feature dimensions, summing across the batch as written in Eq. (1). `V` penalizes standard deviations below one in both domains. `C` penalizes squared off-diagonal sample covariances in both domains. The implementation applies one cross-entropy term and one alignment multiplier, following Figure 1, Section IV-B, and the archived training step's loss composition. This resolves the overlapping loss notation in Eqs. (5)–(6).

| Setting | Default |
| --- | --- |
| Views | CC and MLO, with separate LE and DES runs |
| Image preprocessing | 224 × 224 resize, training flips and rotation, ImageNet normalization |
| Class balancing | Upsample the source minority class to match the majority class |
| Optimizer | AdamW, initial learning rate `5e-5`, weight decay `5e-2`, cosine annealing |
| Training | 100 epochs, batch size 64 per domain, encoder frozen for the first 20 epochs |
| VICFAL | `α=25`, `β=25`, `γ=1`, `λ=0.1` |
| Evaluation | Five patient-wise folds, target AUROC reported as mean and population SD |

Both training commands use the [paper configuration](src/vic_adaptor/paper_config.json) by default. The manuscript specifies the DeiT family and an MLP projection dimension `d`. This implementation uses DeiT-Tiny and a width of 512 from the available training code. It reads supplied fold assignments and evaluates final-epoch checkpoints. The original Table I runs used historical artifacts with differences in projection settings, fold grouping, and checkpoint selection. The Table I values have yet to be reproduced with this implementation.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Use Python 3.10 or newer. The first run may download ImageNet weights through `timm`.

## Repository layout

| File | Purpose |
| --- | --- |
| [model.py](src/vic_adaptor/model.py) | DeiT encoder, classifier, projectors, and VICFAL |
| [data.py](src/vic_adaptor/data.py) | Paired-view inputs and manifest parsing |
| [cli.py](src/vic_adaptor/cli.py) | Training, inference, and patient-wise cross-validation |
| [paper_config.json](src/vic_adaptor/paper_config.json) | Default training settings |

## Five-fold CEM evaluation

Prepare three CSV files for one modality and one adaptation direction. Each row describes the CC and MLO views for one breast examination. Use a common patient ID namespace across both cohorts and unique case IDs within each cohort. Use fold numbers 1 through 5, assigning all rows from the same patient to the same fold. Image paths can be absolute or relative to the CSV.

| Manifest | CSV header |
| --- | --- |
| Source cohort | `case_id,patient_id,fold,cc,mlo,label` |
| Target cohort | `case_id,patient_id,fold,cc,mlo` |
| Target evaluation labels | `case_id,label` |

Use `0` for normal and `1` for false recall. For each fold, the CLI trains on the other four folds from both cohorts. The held-out target fold is scored with its final checkpoint. Evaluation labels are loaded after all five models have been trained and scored. The command writes `fold_aucs.csv` and one checkpoint per fold and prints the mean and population SD. Use a new output directory for each modality and direction.

```bash
vic-adaptor cross-validate \
  --source source_des_folds.csv --target target_des_folds.csv \
  --target-labels target_des_labels.csv --output-dir runs/des_b_to_a \
  --device cuda
```

Run separately for LE and DES in each direction (A→B and B→A). For a single prepared split, `vic-adaptor train --help` and `vic-adaptor predict --help` describe the training and inference commands. The single-split source CSV uses `cc,mlo,label`, and target adaptation and inference CSVs use `cc,mlo`.

The CEM images, patient fold assignments, and evaluation labels must be supplied locally. The repository contains the method implementation and evaluation code.

## Citation

GitHub can export the paper citation from [CITATION.cff](CITATION.cff).
