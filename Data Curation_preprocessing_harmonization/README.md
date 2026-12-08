


# Clinical Data Curation, Preprocessing, and Harmonization

## Overview

This subproject is part of the [Multimodal Breast Cancer Treatment Prediction Project](https://github.com/Pitt-ICCI/Multimodal-BC-Treatment).

The objective is to develop a clinically guided framework for curating, preprocessing, and harmonizing longitudinal clinical data across breast cancer cohorts to improve data quality, cohort comparability, and the generalizability of recurrence prediction models.

The framework goes beyond conventional variable-name matching by incorporating clinical consistency assessment, feature engineering, variable-specific harmonization, and quantitative dataset-shift analysis.

## Objectives

- Develop standardized clinical data preprocessing and quality-control pipelines.
- Identify and resolve inconsistent, redundant, and clinically implausible variables.
- Harmonize clinical features across temporally distinct cohorts.
- Quantify distributional and missingness shifts before and after harmonization.
- Evaluate the impact of harmonization on cross-cohort predictive performance.
- Establish a scalable framework for multi-institutional clinical data integration.

## Framework

```mermaid
flowchart TD
    A[Raw Clinical Data] --> B[Cohort Definition and Quality Control]
    B --> C[Clinical Feature Organization]
    C --> D[Data Quality and Consistency Assessment]
    D --> E[Clinically Guided Harmonization]
    E --> F[Dataset Shift Assessment]
    F --> G[Cross-Cohort Recurrence Prediction]
```

## Study Cohorts

The initial framework was developed and evaluated using two temporally separated breast cancer cohorts from the University of Pittsburgh Medical Center (UPMC).

| Cohort | Diagnosis Period | Sample Size | Median Follow-up |
|---|---|---:|---:|
| Pilot Cohort | Before 2013 | 1,071 | 13.1 years |
| Main Cohort | 2013–2017 | 6,846 | 7.8 years |
| Total | | 7,917 | |

The downstream prediction analysis focuses on eligible patients with ER-positive, HER2-negative breast cancer.

## Methodology

### 1. Data Curation and Quality Control

- Patient eligibility assessment
- Duplicate record identification and resolution
- Clinical date validation
- Identification of invalid and implausible values
- Standardization of missing-value representations
- Exclusion of outcome-related and leakage-prone variables

### 2. Clinical Feature Engineering

Clinical variables are organized into the following domains:

- Demographics
- Reproductive history
- Tumor characteristics
- Molecular biomarkers
- Cancer staging
- Surgical treatment
- Radiation therapy
- Systemic therapy
- Oncotype DX recurrence score

The initial registry extract contains 206 variables. Following curation and feature engineering, 56 predictors were selected for comparative analysis:

- 13 numerical variables
- 38 categorical variables
- 5 binary indicators

### 3. Clinically Guided Harmonization

- Cross-field clinical consistency assessment
- Consolidation of clinically equivalent variables
- Standardization of categorical and numerical representations
- Harmonization of cohort-specific coding conventions
- Clinically defined variable prioritization
- Resolution of treatment-related inconsistencies
- Standardization of sentinel and unavailable-value codes

### 4. Dataset Shift Assessment

Temporal dataset shift is quantified using:

| Analysis | Method |
|---|---|
| Numerical distribution shift | Kolmogorov–Smirnov statistic |
| Categorical distribution shift | Maximum absolute category proportion difference |
| Missingness shift | Absolute difference in missing fractions |
| Multivariate shift | Principal Component Analysis (PCA) |
| Cohort separation | Mahalanobis and Euclidean distances |
| Feature-specific drift thresholds | Permutation testing (1,000 permutations) |

Feature-specific permutation-derived thresholds are used to distinguish detectable dataset shift from random variation.

### 5. Cross-Cohort Recurrence Prediction

The downstream evaluation uses L1-regularized logistic regression to predict breast cancer recurrence over a horizon of up to 10 years.

- Source-cohort-based feature selection
- Missingness threshold assessment
- Source-cohort-based median imputation
- Bidirectional temporal cohort validation
- AUROC-based performance evaluation
- Before- and after-harmonization comparisons

## Preliminary Results

### Data Quality and Cohort Comparability

| Metric | Before Harmonization | After Harmonization | Reduction |
|---|---:|---:|---:|
| Mean absolute missingness difference | 0.145 | 0.058 | 59.7% |
| Mahalanobis distance | 0.930 | 0.736 | 20.9% |
| Euclidean distance | 0.947 | 0.723 | 23.6% |

### Cross-Cohort Predictive Performance

| Training Cohort | Testing Cohort | Before (AUC) | After (AUC) | ΔAUC |
|---|---|---:|---:|---:|
| Main | Pilot | 0.655 | 0.677 | +0.022 |
| Pilot | Main | 0.647 | 0.712 | +0.065 |

Clinically guided harmonization improved cohort comparability and cross-cohort recurrence discrimination while preserving genuine temporal differences.

## Key Contributions

- Clinically informed data harmonization beyond conventional variable mapping.
- Integration of cross-field clinical consistency checks.
- Feature-specific permutation-based dataset shift assessment.
- Differentiation between correctable coding inconsistencies and genuine temporal variation.
- Evaluation of the downstream impact of harmonization on predictive transportability.

## Ongoing and Future Work

- Multi-institutional clinical data harmonization
- External cohort validation
- Robustness assessment across machine learning models
- Time-to-event and survival modeling
- Integration with multimodal imaging and clinical data
- Assessment of cross-institutional model generalizability

## Associated Research

**Clinically Guided Cross-Cohort Curation and Harmonization of Longitudinal Data for Breast Cancer Recurrence Prediction**

Amrata Swami, Dooman Arefan, Margarita Zuley, and Shandong Wu.

SPIE Medical Imaging 2027.

## Data Availability and Privacy

Patient-level clinical data are subject to institutional privacy, ethical, and data-sharing requirements. Access to research data requires appropriate institutional authorization.

Patient-identifiable information must not be uploaded to this repository.

## Research Team

Intelligent Computing for Clinical Imaging (ICCI) Lab

Department of Radiology  
University of Pittsburgh  
University of Pittsburgh Medical Center (UPMC)

## Contact

For questions regarding this research, please contact:

- Dooman Arefan, PhD
- Shandong Wu, PhD

## Parent Repository

[Multimodal-BC-Treatment](https://github.com/Pitt-ICCI/Multimodal-BC-Treatment)
