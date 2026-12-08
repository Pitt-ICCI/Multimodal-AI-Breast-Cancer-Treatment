"""Score the calibration and test splits with a fine-tuned checkpoint.

For each sample, the model scores both candidate answers; the two scores are turned into
probabilities with a softmax, and the binary entropy of those probabilities is the
sample's uncertainty (paper Eq. 1-2). Results are written to
<output-dir>/<split>_predictions.csv for run_workflow.py.

    python scripts/predict.py --dataset cbis_ddsm --checkpoint work/cbis_ddsm/checkpoints/final \
        --split calib=work/cbis_ddsm/splits/calib.csv --split test=work/cbis_ddsm/splits/test.csv \
        --output-dir work/cbis_ddsm/predictions
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_uq.data import MammoVLMDataset  # noqa: E402
from vlm_uq.model import DEFAULT_MODEL_PATH, load_base_model, load_finetuned  # noqa: E402
from vlm_uq.scoring import label_scores, softmax_entropy  # noqa: E402
from vlm_uq.specs import DATASETS, get_spec  # noqa: E402


def score_split(model, ds: MammoVLMDataset, desc: str) -> pd.DataFrame:
    rows = []
    label_ids = [ds.label_ids[0], ds.label_ids[1]]
    for i in tqdm(range(len(ds)), desc=desc):
        s_neg, s_pos = label_scores(model, ds.prompt_ids(i), ds.image_tensor(i), label_ids)
        p_pos, entropy = softmax_entropy(s_neg, s_pos)
        r = ds.df.iloc[i]
        rows.append({
            "sample_id": r["sample_id"],
            "patient_id": r["patient_id"],
            "label": int(r["label"]),
            "rad_positive": int(r["rad_positive"]),
            "score_neg": s_neg,
            "score_pos": s_pos,
            "p_pos": p_pos,
            "vlm_positive": int(s_pos > s_neg),  # ties go to the negative class
            "uncertainty": entropy,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="Checkpoint folder written by train.py (.../checkpoints/final).")
    ap.add_argument("--split", action="append", required=True, metavar="NAME=CSV",
                    help="Split to score, e.g. --split calib=splits/calib.csv --split test=splits/test.csv")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()

    splits = {}
    for item in args.split:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--split expects NAME=CSV, got '{item}'")
        splits[name] = Path(path)

    spec = get_spec(args.dataset)
    tokenizer, model, image_processor = load_base_model(args.model_path)
    load_finetuned(model, args.checkpoint)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in splits.items():
        ds = MammoVLMDataset(pd.read_csv(path), spec, tokenizer, image_processor, model.config)
        out = score_split(model, ds, desc=f"Scoring {name}")
        out_path = args.output_dir / f"{name}_predictions.csv"
        out.to_csv(out_path, index=False)
        print(f"Wrote {len(out)} predictions to {out_path}")


if __name__ == "__main__":
    main()
