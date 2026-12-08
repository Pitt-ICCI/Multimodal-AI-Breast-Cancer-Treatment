"""LoRA fine-tuning of LLaVA-Med for closed-set cancer classification.

The model learns to answer with the label word ("malignant"/"benign" for CBIS-DDSM,
"cancer"/"normal" for CEM); the loss is computed on the answer tokens only. Only the
training split is used. The model after the last epoch is saved to <output-dir>/final.

    python scripts/train.py --dataset cbis_ddsm --train-csv work/cbis_ddsm/splits/train.csv \
        --output-dir work/cbis_ddsm/checkpoints --epochs 50
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_uq.data import MammoVLMDataset, make_collate  # noqa: E402
from vlm_uq.model import DEFAULT_MODEL_PATH, attach_lora, load_base_model, save_finetuned  # noqa: E402
from vlm_uq.specs import DATASETS, get_spec  # noqa: E402

# Training settings used in the paper.
LORA_LR = 1e-4
WEIGHT_DECAY = 0.01
GRAD_ACCUM = 32          # batch size per step comes from the dataset spec (1 for CBIS-DDSM, 4 for CEM)
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--train-csv", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH,
                    help="Hugging Face id or local folder of LLaVA-Med v1.5 (Mistral-7B).")
    args = ap.parse_args()

    spec = get_spec(args.dataset)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    tokenizer, model, image_processor = load_base_model(args.model_path)
    peft_inner = attach_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LORA_LR, weight_decay=WEIGHT_DECAY)
    print(f"Trainable LoRA parameters: {sum(p.numel() for p in params):,}")

    ds = MammoVLMDataset(pd.read_csv(args.train_csv), spec, tokenizer, image_processor, model.config)
    g = torch.Generator()
    g.manual_seed(SEED)
    dl = DataLoader(ds, batch_size=spec.batch_size, shuffle=True, generator=g, num_workers=4,
                    collate_fn=make_collate(tokenizer.pad_token_id))

    scaler = torch.cuda.amp.GradScaler()
    image_dtype = model.get_model().get_vision_tower().dtype
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "mean_loss"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, n_batches = 0.0, len(dl)
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{args.epochs}")
        for i, batch in enumerate(pbar):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                    images=batch["images"].to(device=device, dtype=image_dtype),
                )
            scaler.scale(out.loss / GRAD_ACCUM).backward()
            running += out.loss.item()

            if (i + 1) % GRAD_ACCUM == 0 or (i + 1) == n_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=f"{running / (i + 1):.4f}")

        mean_loss = running / n_batches
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{mean_loss:.6f}"])
        print(f"Epoch {epoch}: mean loss {mean_loss:.4f}")

    ckpt = args.output_dir / "final"
    save_finetuned(peft_inner, ckpt, {"dataset": args.dataset, "epochs": args.epochs,
                                      "model_path": args.model_path})
    print(f"Saved {ckpt}")


if __name__ == "__main__":
    main()
