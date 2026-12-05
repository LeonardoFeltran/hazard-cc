import numpy as np
import pandas as pd
import torch

from .models import expected_rul


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def cmapss_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum())


def evaluate_regression(model, test_loader, max_rul, device):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for x, lengths, landmark, _delta, true_rul in test_loader:
            out = model(x.to(device), lengths, landmark.to(device)).squeeze(-1)
            preds.extend(out.cpu().numpy() * max_rul)
            true.extend(true_rul.numpy())
    predictions = pd.DataFrame({'vehicle_id': test_loader.dataset.unit_ids, 'true_rul': true, 'pred_rul': preds})
    return rmse(true, preds), cmapss_score(true, preds), predictions


def evaluate_hazard(model, test_loader, bin_width, device):
    model.eval()
    censor_head = getattr(model, 'censor_head', False)
    preds, true, hazards, censor = [], [], [], []
    with torch.no_grad():
        for x, lengths, landmark, _delta, true_rul in test_loader:
            logits = model(x.to(device), lengths, landmark.to(device))
            if censor_head:
                n_bins = logits.shape[1] // 2
                censor.append(torch.sigmoid(logits[:, n_bins:]).cpu().numpy())
                logits = logits[:, :n_bins]
            rul, _ = expected_rul(logits, bin_width=bin_width)
            preds.extend(rul.cpu().numpy())
            true.extend(true_rul.numpy())
            hazards.append(torch.sigmoid(logits).cpu().numpy())
    hazards = np.concatenate(hazards)
    columns = [pd.DataFrame({'vehicle_id': test_loader.dataset.unit_ids, 'true_rul': true, 'pred_rul': preds}),
               pd.DataFrame(hazards, columns=[f'hazard_bin_{k}' for k in range(hazards.shape[1])])]
    if censor_head:
        censor = np.concatenate(censor)
        columns.append(pd.DataFrame(censor, columns=[f'censor_hazard_bin_{k}' for k in range(censor.shape[1])]))
    return rmse(true, preds), cmapss_score(true, preds), pd.concat(columns, axis=1)
