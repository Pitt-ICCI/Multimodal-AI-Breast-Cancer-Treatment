# VLM-Based Breast Cancer Classification
Yang Ye, Zhiwei Gong, Zhengbo Zhou, Dooman Arefan, Margarita Zuley, Shandong Wu, Medical Vision-Language Models for Multimodal Breast Cancer Diagnosis on Contrast Enhanced Mammography, SPIE Medical Imaging – Imaging Informatics, Feb. 15-19, 2026, Vancouver, Canada (Oral presentation) [[Proceeding Record](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13930/139300B/Medical-visionlanguage-models-for-multimodal-breast-cancer-diagnosis-on-contrastenhanced/10.1117/12.3087787.full)]

## Overview
This project explores multimodal benign-malignant breast lesion classification on the CDD-CESM dataset. Frozen PMC-CLIP encoders extract features from mammography images (low-energy or subtracted images) and text descriptions generated from structured radiology annotations. The image and text features are concatenated and used to train a lightweight multilayer perceptron (MLP) classifier. The study compares this supervised approach with zero-shot PMC-CLIP classification.

## Current Files
| File | Description |
| --- | --- |
| `Dataset_E1_new_without.py` | Prepares E1 image paths, text descriptions, and labels; generates `E1_without.csv`. |
| `Dataset_E2_mass_enhanced.py` | Prepares E2 data from the mass enhancement worksheet; generates `E2_enhanced.csv`. |
| `Dataset_E2_two.py` | Combines the mass description and mass enhancement worksheets; generates `E2_two.csv`. |
| `zeroshot_E2_two_without.py` | Evaluates pretrained PMC-CLIP on E2 data using benign and malignant class prompts. |

