# Sta-Risk
Official implementation of A Deep Learning Model Incorporating Spatio-Temporal Asymmetries on Longitudinal Mammograms to Predict Breast Cancer Risk
- `config.py`: argument parsing, reproducibility, and DDP port/world-size helpers
- `data.py`: dataset loading and image transforms
- `model.py`: multi-view encoder, additive hazard head, and LTSA model
- `losses.py`: survival and side-asymmetry losses
- `metrics.py`: ROC-AUC and AUPRC helpers
- `training.py`: fold construction, DDP worker, and training loop
