"""Loading LLaVA-Med, attaching LoRA adapters, and saving / restoring fine-tuned weights."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

DEFAULT_MODEL_PATH = "microsoft/llava-med-v1.5-mistral-7b"

# LoRA settings used in the paper.
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
# Attention projections of the Mistral language model. Matched with re.fullmatch against
# module names inside LlavaMistralModel, so the CLIP vision tower (prefixed with
# "vision_tower.") is not adapted. The vision tower and the projector stay frozen.
LLM_ATTENTION_REGEX = r"layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def load_base_model(model_path: str = DEFAULT_MODEL_PATH, device: str = "cuda"):
    """Load LLaVA-Med v1.5 (Mistral-7B) in fp16. Returns (tokenizer, model, image_processor)."""
    from llava.model.builder import load_pretrained_model

    # The builder dispatches on the model name: it must contain "llava" and "mistral".
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name="llava-med-v1.5-mistral-7b",
        device=device,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.get_model().config.use_cache = False
    return tokenizer, model, image_processor


def attach_lora(model):
    """Freeze LLaVA-Med and inject LoRA adapters into the language model, in place.

    Returns the PEFT wrapper (used only to save the adapter). The original `model`
    object keeps working as before, now with LoRA layers inside.
    """
    model.requires_grad_(False)
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                     target_modules=LLM_ATTENTION_REGEX, bias="none")
    peft_inner = get_peft_model(model.get_model(), cfg)
    # Keep trainable weights in fp32 (required by the fp16 GradScaler).
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return peft_inner


def save_finetuned(peft_inner, out_dir, info: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_inner.save_pretrained(str(out_dir))
    if info:
        (out_dir / "training_info.json").write_text(json.dumps(info, indent=2))


def load_finetuned(model, ckpt_dir):
    """Inject a saved LoRA adapter into a freshly loaded base model."""
    inner = model.get_model()
    PeftModel.from_pretrained(inner, str(ckpt_dir))  # injects in place
    model.to(next(inner.parameters()).device)
    model.eval()
    return model
