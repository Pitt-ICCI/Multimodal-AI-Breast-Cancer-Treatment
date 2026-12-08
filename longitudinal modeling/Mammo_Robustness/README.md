# Longitudinal Mammogram Exam-Based Breast Cancer Diagnosis Models: Vulnerability to Adversarial Attacks

**Zhengbo Zhou**, Degan Hao, Dooman Arefan, Margarita Zuley, Jules Sumkin, Lars Grimm, James Joshi, and Shandong Wu

**MICCAI Deep-Breath Workshop 2025** · [Paper](https://doi.org/10.1007/978-3-032-05559-0_35)

## Overview

Longitudinal mammography models compare prior and current exams to detect changes relevant to breast cancer diagnosis. Our study asks whether an unchanged prior exam makes the model more resilient when the **current exam** is perturbed.

We evaluated this question in a case-control cohort of **590 patients**, each with two sequential mammography exams. The study found that the longitudinal model could still make incorrect predictions when only the current exam was perturbed, even though the prior exam remained unchanged.

## What this repository includes

This evaluation companion compares **existing paired predictions** from clean and robustness-test conditions on the same exams. It reports AUROC, balanced accuracy, sensitivity, and specificity, along with paired differences and patient-clustered bootstrap confidence intervals.

The repository includes a synthetic example and unit tests. It does not include patient images, model checkpoints, or code for generating adversarial inputs.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m mammo_robustness examples/synthetic_predictions.csv --threshold 0.5 --bootstrap 1000
python -m unittest discover -s tests -v
```

The synthetic example demonstrates the evaluator. It does not reproduce the paper’s results.

## Citation

If you use this work, please cite the [published chapter](https://doi.org/10.1007/978-3-032-05559-0_35). Citation metadata is available in `CITATION.cff`.
