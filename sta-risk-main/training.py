import os

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from .config import parse_args, resolve_master_port, resolve_world_size, set_seed
from .data import build_full_dataset
from .losses import discrete_time_survival_loss, months_to_interval, side_asymmetric_loss
from .metrics import compute_time_based_auc, compute_time_based_auprc
from .model import LTSA_Model


def ddp_worker(rank, world_size, fold, train_idx, val_idx, all_samples, args, fold_results):
    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    train_subset = Subset(all_samples, train_idx)
    val_subset = Subset(all_samples, val_idx)

    train_sampler = DistributedSampler(train_subset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_subset, num_replicas=world_size, rank=rank, shuffle=False)

    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )

    model = LTSA_Model(embedding_dim=768, num_layers=2, num_heads=8, dropout=0.1).to(device)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    side_loss_weight = 0.01
    margin_distance = 40.0

    for epoch in range(args.num_epochs):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)

        model.train()
        running_loss = 0.0
        for images, evt, visit_times, seq_len, tte, evt2 in train_loader:
            images = images.to(device, non_blocking=True)
            evt = evt.to(device, non_blocking=True)
            visit_times = visit_times.to(device, non_blocking=True)
            evt2 = evt2.to(device, non_blocking=True)
            intervals = torch.tensor(months_to_interval(tte.numpy(), 5), device=device)

            optimizer.zero_grad()
            hazards, side_tuple = model(images, visit_times, seq_len, return_side=True)
            cc_left, cc_right, mlo_left, mlo_right = side_tuple
            loss_survival = discrete_time_survival_loss(hazards, intervals, evt, w_event=30, w_censor=1.06)
            loss_side = side_asymmetric_loss(
                cc_left,
                cc_right,
                mlo_left,
                mlo_right,
                event_indicator=evt2,
                margin=margin_distance,
                alpha=side_loss_weight,
            )
            loss = loss_survival + loss_side
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_subset)

        model.eval()
        val_running_loss = 0.0
        local_hazards = []
        local_times = []
        local_events = []
        with torch.no_grad():
            for images, evt, visit_times, seq_len, tte, evt2 in val_loader:
                images = images.to(device, non_blocking=True)
                evt = evt.to(device, non_blocking=True)
                visit_times = visit_times.to(device, non_blocking=True)
                evt2 = evt2.to(device, non_blocking=True)
                intervals = torch.tensor(months_to_interval(tte.numpy(), 5), device=device)

                hazards, side_tuple = model(images, visit_times, seq_len, return_side=True)
                cc_left, cc_right, mlo_left, mlo_right = side_tuple
                loss_survival = discrete_time_survival_loss(hazards, intervals, evt, w_event=30, w_censor=1.06)
                loss_side = side_asymmetric_loss(
                    cc_left,
                    cc_right,
                    mlo_left,
                    mlo_right,
                    event_indicator=evt2,
                    margin=margin_distance,
                    alpha=side_loss_weight,
                )
                val_running_loss += (loss_survival + loss_side).item() * images.size(0)

                local_hazards.append(hazards.detach().cpu().numpy())
                local_times.extend(tte.numpy())
                local_events.extend(evt.detach().cpu().numpy())

        val_loss = val_running_loss / len(val_subset)

        local_haz = np.concatenate(local_hazards, axis=0)
        risk_scores = np.cumsum(local_haz, axis=1)[:, -1]
        cidx_local = concordance_index(local_times, -risk_scores, local_events) if len(local_haz) > 0 else 0.5

        one_yr_auc = compute_time_based_auc(local_times, local_events, risk_scores, cutoff_months=12)
        two_yr_auc = compute_time_based_auc(local_times, local_events, risk_scores, cutoff_months=24)
        three_yr_auc = compute_time_based_auc(local_times, local_events, risk_scores, cutoff_months=36)
        four_yr_auc = compute_time_based_auc(local_times, local_events, risk_scores, cutoff_months=48)
        five_yr_auc = compute_time_based_auc(local_times, local_events, risk_scores, cutoff_months=60)
        one_yr_auprc = compute_time_based_auprc(local_times, local_events, risk_scores, cutoff_months=12)
        two_yr_auprc = compute_time_based_auprc(local_times, local_events, risk_scores, cutoff_months=24)
        three_yr_auprc = compute_time_based_auprc(local_times, local_events, risk_scores, cutoff_months=36)
        four_yr_auprc = compute_time_based_auprc(local_times, local_events, risk_scores, cutoff_months=48)
        five_yr_auprc = compute_time_based_auprc(local_times, local_events, risk_scores, cutoff_months=60)

        cidx_t = torch.tensor([cidx_local], dtype=torch.float32, device=device)
        auc1_t = torch.tensor([one_yr_auc], dtype=torch.float32, device=device)
        auc2_t = torch.tensor([two_yr_auc], dtype=torch.float32, device=device)
        auc3_t = torch.tensor([three_yr_auc], dtype=torch.float32, device=device)
        auc4_t = torch.tensor([four_yr_auc], dtype=torch.float32, device=device)
        auc5_t = torch.tensor([five_yr_auc], dtype=torch.float32, device=device)
        auprc1_t = torch.tensor([one_yr_auprc], dtype=torch.float32, device=device)
        auprc2_t = torch.tensor([two_yr_auprc], dtype=torch.float32, device=device)
        auprc3_t = torch.tensor([three_yr_auprc], dtype=torch.float32, device=device)
        auprc4_t = torch.tensor([four_yr_auprc], dtype=torch.float32, device=device)
        auprc5_t = torch.tensor([five_yr_auprc], dtype=torch.float32, device=device)
        train_loss_t = torch.tensor([train_loss], device=device)
        val_loss_t = torch.tensor([val_loss], device=device)

        dist.all_reduce(cidx_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auc1_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auc2_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auc3_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auc4_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auc5_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auprc1_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auprc2_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auprc3_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auprc4_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(auprc5_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(train_loss_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_loss_t, op=dist.ReduceOp.SUM)

        cidx_g = cidx_t.item() / world_size
        auc1_g = auc1_t.item() / world_size
        auc2_g = auc2_t.item() / world_size
        auc3_g = auc3_t.item() / world_size
        auc4_g = auc4_t.item() / world_size
        auc5_g = auc5_t.item() / world_size
        auprc1_g = auprc1_t.item() / world_size
        auprc2_g = auprc2_t.item() / world_size
        auprc3_g = auprc3_t.item() / world_size
        auprc4_g = auprc4_t.item() / world_size
        auprc5_g = auprc5_t.item() / world_size
        train_loss_g = train_loss_t.item() / world_size
        val_loss_g = val_loss_t.item() / world_size

        if rank == 0:
            print(
                f"[Fold {fold}] Epoch {epoch + 1}/{args.num_epochs} "
                f"TrainLoss={train_loss_g:.4f} ValLoss={val_loss_g:.4f} "
                f"C-index={cidx_g:.4f} 1yAUC={auc1_g:.4f} 2yAUC={auc2_g:.4f} "
                f"3yAUC={auc3_g:.4f} 4yAUC={auc4_g:.4f} 5yAUC={auc5_g:.4f} "
                f"1yAUPRC={auprc1_g:.4f} 2yAUPRC={auprc2_g:.4f} "
                f"3yAUPRC={auprc3_g:.4f} 4yAUPRC={auprc4_g:.4f} 5yAUPRC={auprc5_g:.4f}"
            )

    if rank == 0:
        fold_results[fold] = {
            "fold": fold,
            "final_train_loss": train_loss_g,
            "final_val_loss": val_loss_g,
            "final_c_index": cidx_g,
            "1y_auc": auc1_g,
            "2y_auc": auc2_g,
            "3y_auc": auc3_g,
            "4y_auc": auc4_g,
            "5y_auc": auc5_g,
            "1y_auprc": auprc1_g,
            "2y_auprc": auprc2_g,
            "3y_auprc": auprc3_g,
            "4y_auprc": auprc4_g,
            "5y_auprc": auprc5_g,
        }

    dist.destroy_process_group()


def build_patient_folds(full_dataset, num_folds, seed):
    patient_dict = {}
    start_idx = 0
    for dataset in full_dataset.datasets:
        for i, sample in enumerate(dataset.samples):
            patient_id = sample["patient_id"]
            label = sample["event_indicator"]
            global_index = start_idx + i
            if patient_id not in patient_dict:
                patient_dict[patient_id] = {"label": label, "indices": []}
            patient_dict[patient_id]["indices"].append(global_index)
        start_idx += len(dataset.samples)

    unique_pids = list(patient_dict.keys())
    pid_labels = [patient_dict[pid]["label"] for pid in unique_pids]

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    folds = []
    for fold_idx, (train_p, val_p) in enumerate(skf.split(unique_pids, pid_labels)):
        train_idx = []
        val_idx = []
        for patient_id in [unique_pids[i] for i in train_p]:
            train_idx.extend(patient_dict[patient_id]["indices"])
        for patient_id in [unique_pids[i] for i in val_p]:
            val_idx.extend(patient_dict[patient_id]["indices"])
        folds.append((fold_idx, train_idx, val_idx))
    return folds


def main():
    args = parse_args()
    set_seed(args.seed)
    args.master_port = resolve_master_port(args)
    args.world_size = resolve_world_size(args)

    full_dataset = build_full_dataset(args)
    folds = build_patient_folds(full_dataset, args.num_folds, args.seed)

    manager = mp.Manager()
    fold_results = manager.dict()

    for fold_idx, train_idx, val_idx in folds:
        print(f"\n===== Starting Fold {fold_idx} =====")
        mp.spawn(
            ddp_worker,
            nprocs=args.world_size,
            args=(args.world_size, fold_idx, train_idx, val_idx, full_dataset, args, fold_results),
        )

    print("\nAll folds finished! Results:")
    final_results = dict(fold_results)
    for fold in sorted(final_results.keys()):
        res = final_results[fold]
        print(
            f"Fold {res['fold']}: "
            f"FinalValLoss={res['final_val_loss']:.4f}, "
            f"C-index={res['final_c_index']:.4f}, "
            f"1yAUC={res['1y_auc']:.4f}, 2yAUC={res['2y_auc']:.4f}, "
            f"3yAUC={res['3y_auc']:.4f}, 4yAUC={res['4y_auc']:.4f}, "
            f"5yAUC={res['5y_auc']:.4f}, "
            f"1yAUPRC={res['1y_auprc']:.4f}, 2yAUPRC={res['2y_auprc']:.4f}, "
            f"3yAUPRC={res['3y_auprc']:.4f}, 4yAUPRC={res['4y_auprc']:.4f}, "
            f"5yAUPRC={res['5y_auprc']:.4f}"
        )
