import argparse
import random
import socket

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_free_port(host: str) -> int:
    """Reserve an ephemeral local port for DDP rendezvous."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        return sock.getsockname()[1]


def resolve_master_port(args) -> int:
    requested_port = int(args.master_port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((args.master_addr, requested_port))
            return requested_port
        except OSError:
            fallback_port = _find_free_port(args.master_addr)
            print(
                f"[DDP] master_port {requested_port} is busy; using free port {fallback_port} instead.",
                flush=True,
            )
            return fallback_port


def resolve_world_size(args) -> int:
    available_gpus = torch.cuda.device_count()
    if available_gpus < 1:
        raise RuntimeError(
            "predict_both_patient_proposed.py requires at least one CUDA device, "
            f"but torch.cuda.device_count() returned {available_gpus}."
        )

    requested_world_size = int(args.world_size)
    if requested_world_size > available_gpus:
        print(
            f"[DDP] requested world_size={requested_world_size}, "
            f"but only {available_gpus} CUDA device(s) are visible; "
            f"using world_size={available_gpus}.",
            flush=True,
        )
        return available_gpus

    if requested_world_size < 1:
        raise ValueError(f"--world_size must be >= 1, got {requested_world_size}.")

    return requested_world_size


def parse_args():
    parser = argparse.ArgumentParser(
        description="5-fold cross-validation + DDP training for the proposed LTSA risk model"
    )
    parser.add_argument(
        "--cancer_dir",
        type=str,
        default="/ocean/projects/med200004p/shared/zhengbo/CSAW-variable/Cancer",
    )
    parser.add_argument(
        "--control_dir",
        type=str,
        default="/ocean/projects/med200004p/shared/zhengbo/CSAW-variable/Control",
    )
    parser.add_argument("--max_seq_len", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--prob", type=float, default=0.9)
    parser.add_argument("--degree", type=int, default=30)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=4, help="Number of GPUs to use for DDP")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--master_addr", type=str, default="127.0.0.1")
    parser.add_argument("--master_port", type=str, default="29500")
    return parser.parse_args()
