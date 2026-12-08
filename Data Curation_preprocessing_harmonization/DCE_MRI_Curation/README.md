
# Automated Breast DCE-MRI Curation and Temporal Phase Parsing

## Overview

This subproject is part of the [Multimodal Breast Cancer Treatment Project](https://github.com/Pitt-ICCI/Multimodal-BC-Treatment).

We developed a two-stage, large language model (LLM)-assisted DICOM metadata pipeline for automated identification, curation, and temporal organization of dynamic contrast-enhanced breast MRI (DCE-MRI) acquisitions across multiple institutions.

The framework combines deterministic rules with a locally deployed LLM to address heterogeneous imaging protocols, scanner-specific naming conventions, and complex temporal acquisition structures without processing image pixels.

## Objectives

- Automate identification of original breast DCE-MRI acquisitions.
- Distinguish original source acquisitions from derived and processed images.
- Accommodate heterogeneous DICOM metadata across institutions and scanner vendors.
- Identify axial and sagittal DCE-MRI acquisitions.
- Characterize temporal phase counts and acquisition storage patterns.
- Assign standardized pre- and post-contrast phase labels to individual DICOM images.
- Establish a scalable imaging data curation pipeline for downstream quantitative imaging and AI applications.

## Study Cohorts

The framework was evaluated using 4,815 breast MRI examinations from three institutions.

| Institution | MRI Examinations | MR Series | DICOM Images |
|---|---:|---:|---:|
| MD Anderson Cancer Center (MDACC) | 1,726 | 26,597 | 8,466,692 |
| Duke University | 946 | 11,699 | 1,609,210 |
| University of Pittsburgh Medical Center (UPMC) | 2,143 | 14,842 | 2,981,904 |
| **Total** | **4,815** | **53,138** | **13,057,806** |

## Pipeline Architecture

```mermaid
flowchart TD
    A[Multi-Institutional Breast MRI Data] --> B[DICOM Metadata Extraction]
    B --> C[Deterministic Prefiltering]
    C --> D[Local LLM-Assisted Selection]
    D --> E[Deterministic Safeguards]
    E --> F[Orientation Assessment and QC]
    F --> G[Original DCE-MRI Acquisition]
    G --> H[Temporal and Spatial Metadata Mapping]
    H --> I[Phase Count and Storage Pattern Detection]
    I --> J[Temporal Phase Order Inference]
    J --> K[Per-DICOM Phase Labeling]
    K --> L[Quality Control and CSV Export]
```

## Methodology

### Stage 1: Automated DCE-MRI Identification

#### DICOM Metadata Extraction

The pipeline extracts and analyzes series-level DICOM metadata, including:

- SeriesDescription
- ProtocolName
- SequenceName
- ImageType
- MRAcquisitionType
- ImageOrientationPatient
- ImagesInAcquisition
- TemporalPositionIdentifier
- NumberOfTemporalPositions
- AcquisitionNumber
- StudyInstanceUID
- SeriesInstanceUID

Dataset-specific inventory adapters accommodate different institutional DICOM directory structures.

#### Deterministic Prefiltering

Clearly non-DCE and derived acquisitions are excluded, including:

- Localizer images
- T2-weighted and STIR acquisitions
- Diffusion-weighted and ADC images
- Subtraction images
- Maximum intensity projections (MIP)
- Reformatted images
- Other processed acquisitions

#### LLM-Assisted Selection

A locally deployed Qwen2.5-7B-Instruct model interprets heterogeneous DICOM metadata and identifies candidate original axial DCE-MRI acquisitions.

The model returns structured JSON outputs containing:

- Selected candidate identifiers
- Primary candidate identifier
- Acquisition target type
- Categorical confidence
- Manual-review status
- Alternative candidates
- Selection rationale

#### Deterministic Safeguards

Post-processing rules address:

- Single-series multiphase acquisitions
- PRE + DYNAMIC acquisitions
- DIXON WATER/FAT acquisitions
- Multi-series phase acquisitions
- Duplicate and derived series
- Acquisition completeness
- Sagittal DCE recovery

Examinations with insufficient or conflicting evidence are flagged for manual review rather than forced selection.

### Stage 2: Temporal Phase Parsing

The second stage identifies and organizes temporal phases using temporal and spatial DICOM metadata.

Supported acquisition storage patterns include:

- Combined: all phases stored within a single series.
- Split: individual phases stored across separate series.
- Mixed: a combination of split and combined acquisitions.

Temporal phase ordering incorporates:

- TemporalPositionIdentifier
- AcquisitionNumber
- TriggerTime
- InstanceNumber
- AcquisitionTime
- ContentTime
- Repeated spatial image positions

Each resolved DICOM image receives a standardized temporal phase label.

| Phase Number | Phase Label |
|---:|---|
| 0 | PRE |
| 1 | POST_1 |
| 2 | POST_2 |
| 3 | POST_3 |
| N | POST_N |

Ambiguous phase assignments are retained for manual review.

## Quality Control

Quality-control procedures assess:

- Original source acquisition identification
- Acquisition orientation
- Temporal phase count
- Spatial-volume completeness
- Missing or repeated DICOM instances
- Unresolved temporal phase assignments
- Consistency between selected acquisitions and image inventories
- One-to-one FilePath reconciliation

A phase count of 4–6 is used as an expected QC range rather than a strict exclusion criterion.

## Preliminary Results

### DCE-MRI Identification

| Institution | Total Exams | Automatically Identified | Identification Rate | Manual Review |
|---|---:|---:|---:|---:|
| MDACC | 1,726 | 1,711 | 99.1% | 15 |
| Duke | 946 | 925 | 97.8% | 21 |
| UPMC | 2,143 | 2,050 | 95.7% | 93 |
| **Total** | **4,815** | **4,686** | **97.3%** | **129** |

### Rule-Based Comparison (MDACC)

| Metric | Result |
|---|---:|
| Rule-based resolved examinations | 1,584 |
| LLM-assisted resolved examinations | 1,711 |
| Concordant selections | 1,583 |
| Concordance | 99.93% |
| Net increase in resolved examinations | 127 |

Concordance represents internal consistency with the rule-based comparator rather than independently validated identification accuracy.

### Temporal Phase Parsing

| Metric | Result |
|---|---:|
| Automatically identified examinations | 4,686 |
| Examinations passing phase-labeling QC | 4,682 |
| Examination-level QC pass rate | 99.91% |
| Selected DICOM images | 5,920,548 |
| Successfully labeled DICOM images | 5,920,330 |
| Image-level labeling coverage | 99.996% |
| Unresolved DICOM images | 218 |
| FilePath reconciliation rate | 100% |

### Acquisition Storage Patterns

| Storage Pattern | Examinations |
|---|---:|
| Combined within one series | 3,509 |
| Separated across multiple series | 1,174 |
| Mixed | 3 |
| **Total** | **4,686** |

## Key Contributions

- Metadata-only automated DCE-MRI curation.
- Hybrid LLM-assisted and deterministic decision framework.
- Multi-institutional imaging data organization.
- Support for heterogeneous temporal acquisition structures.
- Standardized per-DICOM temporal phase labeling.
- Conservative manual-review mechanisms for uncertain cases.
- Preservation of original source DICOM files.

## Pipeline Outputs

### Examination-Level Outputs

- Selected source SeriesInstanceUID(s)
- Acquisition orientation
- Estimated temporal phase count
- Manual-review status

### DICOM-Level Outputs

- FilePath
- Study and series identifiers
- DCE_Phase_Number
- Standardized temporal phase label
- Phase-assignment information
- Quality-control information

The final output consists of per-DICOM phase-label tables that can be integrated into downstream imaging analysis pipelines without physically reorganizing the original DICOM files.

## Applications

- Breast cancer recurrence prediction
- Quantitative DCE-MRI analysis
- Imaging biomarker extraction
- Radiomics and deep learning
- Multi-institutional imaging data harmonization
- Multimodal breast cancer prognosis modeling

## Future Work

- Independent expert validation
- Evaluation on additional institutional datasets
- Further assessment of cross-institutional robustness
- Integration with downstream imaging preprocessing and quantitative analysis

## Associated Research

**Automated Curation of Breast MRI Acquisitions for Large-Scale Imaging Studies**

Zhiwei Gong, Dooman Arefan, Jonah Belback, and Shandong Wu.

SPIE Medical Imaging 2027.

## Data Availability and Privacy

The imaging datasets are subject to institutional IRB, HIPAA, and data-sharing requirements.

Patient-level imaging data and protected health information must not be uploaded to this repository.

## Research Team

Intelligent Computing for Clinical Imaging (ICCI) Lab

Department of Radiology  
University of Pittsburgh  
University of Pittsburgh Medical Center (UPMC)

## Contact

- Zhiwei Gong
- Dooman Arefan, PhD
- Shandong Wu, PhD (wus3@upmc.edu)

## Parent Project

[Multimodal-BC-Treatment](https://github.com/Pitt-ICCI/Multimodal-BC-Treatment)

