import numpy as np
import torch
import torch.nn.functional as F


def side_asymmetric_loss(
    cc_left,
    cc_right,
    mlo_left,
    mlo_right,
    event_indicator,
    margin=1.0,
    alpha=1.0,
):
    """
    cc_left, cc_right, mlo_left, mlo_right: each [B, seq_len, embedding_dim]
    event_indicator: shape [B]
    """
    dist_cc = torch.norm(cc_left - cc_right, p=2, dim=-1)
    dist_mlo = torch.norm(mlo_left - mlo_right, p=2, dim=-1)
    dist = 0.5 * (dist_cc + dist_mlo)

    batch_size = event_indicator.shape[0]
    seq_len = dist.shape[1]
    repeated_event = event_indicator.unsqueeze(1).expand(batch_size, seq_len)

    cancer_mask = repeated_event == 1
    control_mask = repeated_event == 0

    if cancer_mask.any():
        loss_cancer = F.relu(margin - dist[cancer_mask]).mean()
    else:
        loss_cancer = torch.tensor(0.0, device=dist.device)

    if control_mask.any():
        loss_control = F.relu(dist[control_mask] - margin).mean()
    else:
        loss_control = torch.tensor(0.0, device=dist.device)

    return alpha * (loss_cancer + loss_control)


def months_to_interval(tte, max_years=5):
    intervals = np.ceil(tte / 12).astype(int)
    intervals = np.clip(intervals, 1, max_years)
    return intervals


def discrete_time_survival_loss(hazards, times, events, w_event=1.0, w_censor=1.0, eps=1e-7):
    batch_size, _ = hazards.shape
    device = hazards.device
    log_lik = torch.zeros(batch_size, device=device)

    for i in range(batch_size):
        time_i = int(times[i].item())
        event_i = int(events[i].item())

        if time_i > 1:
            survive_probs = 1.0 - hazards[i, : time_i - 1]
            log_survival = torch.log(survive_probs + eps).sum()
        else:
            log_survival = 0.0

        if event_i == 1:
            log_event = torch.log(hazards[i, time_i - 1] + eps)
            log_lik[i] = (log_survival + log_event) * w_event
        else:
            survive_probs_ti = 1.0 - hazards[i, :time_i]
            log_surv_ti = torch.log(survive_probs_ti + eps).sum()
            log_lik[i] = log_surv_ti * w_censor

    total_weight = w_event * events.sum() + w_censor * (batch_size - events.sum())
    if total_weight > 0:
        return -log_lik.sum() / total_weight
    return -log_lik.mean()
