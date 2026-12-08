# VLM Uncertainty

LoRA fine-tuning of LLaVA-Med for cancer classification on mammograms, with an uncertainty
threshold read off a risk-coverage curve to decide which VLM predictions to accept in a
radiologist–VLM collaboration workflow. Two datasets: CBIS-DDSM (masses) and contrast-enhanced
mammography (CEM).

## Setup

Install PyTorch with CUDA for your system, then:

```bash
pip install --no-deps "git+https://github.com/microsoft/LLaVA-Med.git@30697ca50b5c29a8e955c99330b259776aef27b9"
pip install -r requirements.txt
```

## Usage

Run from this folder. Outputs go under `work/`.

CBIS-DDSM (JPEG release with `csv/` and `jpeg/` folders, see `scripts/prepare_cbis_ddsm.py`):

```bash
CBIS_ROOT=/path/to/cbis-ddsm bash scripts/run_cbis_ddsm.sh
```

CEM (your own data; folder layout in `scripts/prepare_cem.py`):

```bash
CEM_ROOT=/path/to/cem bash scripts/run_cem.sh
```

Each script runs the steps below, which can also be run one by one:

1. `prepare_cbis_ddsm.py` / `prepare_cem.py`: build the metadata CSV
2. `make_splits.py`: patient-level split into train / calibration / test
3. `train.py`: LoRA fine-tuning (`EPOCHS=50` by default)
4. `predict.py`: score the calibration and test sets
5. `run_workflow.py`: calibrate the uncertainty threshold for each maximum risk
   (`--max-risk 0.05 0.10 0.20`) and evaluate the workflow on the test set
