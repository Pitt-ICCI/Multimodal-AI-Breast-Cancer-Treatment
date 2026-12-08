"""Torch dataset and collate function for LLaVA-Med fine-tuning and scoring."""

from __future__ import annotations

from typing import Dict, List

import cv2
import pandas as pd
import torch
from llava.constants import IMAGE_TOKEN_INDEX
from llava.mm_utils import process_images, tokenizer_image_token
from PIL import Image
from torch.utils.data import Dataset

from .prompts import build_llava_prompt
from .specs import DatasetSpec, check_columns

IGNORE_INDEX = -100


def encode_label(tokenizer, word: str) -> torch.Tensor:
    """Token ids of an answer word (a leading space keeps tokenization stable)."""
    return torch.tensor(tokenizer.encode(" " + word, add_special_tokens=False), dtype=torch.long)


def load_image(path: str, square_resize=None) -> Image.Image:
    if square_resize:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (square_resize, square_resize))
        return Image.fromarray(img)
    return Image.open(path).convert("RGB")


class MammoVLMDataset(Dataset):
    """One row of the split CSV -> (prompt + answer tokens, answer-only labels, image tensor)."""

    def __init__(self, df: pd.DataFrame, spec: DatasetSpec, tokenizer, image_processor,
                 model_config, conv_mode: str = "vicuna_v1"):
        check_columns(df, spec)
        self.df = df.reset_index(drop=True)
        self.spec = spec
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode
        self.mm_use_im_start_end = getattr(model_config, "mm_use_im_start_end", False)
        self.label_ids = {0: encode_label(tokenizer, spec.neg_label),
                          1: encode_label(tokenizer, spec.pos_label)}

    def __len__(self) -> int:
        return len(self.df)

    def prompt_ids(self, idx: int) -> torch.Tensor:
        row = self.df.iloc[idx]
        prompt = build_llava_prompt(self.spec.user_text(row), self.conv_mode, self.mm_use_im_start_end)
        return tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")

    def image_tensor(self, idx: int) -> torch.Tensor:
        img = load_image(self.df.iloc[idx]["image_path"], self.spec.square_resize)
        x = process_images([img], self.image_processor, self.model_config)
        if isinstance(x, list):
            x = x[0]
        if x.dim() == 4:
            x = x[0]
        return x  # [3, H, W]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt = self.prompt_ids(idx)
        answer = self.label_ids[int(self.df.iloc[idx]["label"])]
        input_ids = torch.cat([prompt, answer])
        labels = torch.cat([torch.full_like(prompt, IGNORE_INDEX), answer])
        return {"input_ids": input_ids, "labels": labels, "image": self.image_tensor(idx)}


def make_collate(pad_token_id: int):
    """Right-pad to the longest sequence; padding is masked out and ignored by the loss."""

    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].numel() for b in batch)
        n = len(batch)
        input_ids = torch.full((n, max_len), pad_token_id, dtype=torch.long)
        labels = torch.full((n, max_len), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((n, max_len), dtype=torch.long)
        for i, b in enumerate(batch):
            L = b["input_ids"].numel()
            input_ids[i, :L] = b["input_ids"]
            labels[i, :L] = b["labels"]
            attention_mask[i, :L] = 1
        images = torch.stack([b["image"] for b in batch], dim=0)
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": attention_mask, "images": images}

    return collate
