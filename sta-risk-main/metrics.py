from sklearn.metrics import average_precision_score, roc_auc_score


def compute_time_based_auc(event_times, event_inds, risk_scores, cutoff_months=12):
    """
    Creates a binary label: 1 if (event=1 AND time<=cutoff), else 0,
    then computes ROC-AUC on (label vs. risk_scores).
    """
    y_true = []
    y_score = []
    for time_to_event, event_indicator, risk_score in zip(event_times, event_inds, risk_scores):
        y_true.append(1 if (event_indicator == 1 and time_to_event <= cutoff_months) else 0)
        y_score.append(risk_score)

    if len(set(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_score)


def compute_time_based_auprc(event_times, event_inds, risk_scores, cutoff_months=12):
    y_true = []
    y_score = []
    for time_to_event, event_indicator, risk_score in zip(event_times, event_inds, risk_scores):
        y_true.append(1 if (event_indicator == 1 and time_to_event <= cutoff_months) else 0)
        y_score.append(risk_score)

    if len(set(y_true)) < 2:
        return float(y_true[0]) if y_true else 0.0
    return average_precision_score(y_true, y_score)
