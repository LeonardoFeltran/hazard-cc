import torch
import torch.nn.functional as F


class Loss:
    components = None

    def __call__(self, outputs, target_a, target_b):
        raise NotImplementedError


class MSELoss(Loss):
    """Squared error of the scaled residual time. Used with failed units only (censored units removed)."""

    def __call__(self, outputs, r, _delta):
        return F.mse_loss(outputs.squeeze(-1), r)


class SurvLoss(Loss):
    """SurvLoss (Rahat and Kharazian, PHM Europe 2024) with squared error. Failed units contribute their full
    error. A censored unit only contributes when the prediction is below its censoring time, since the unit is
    known to survive at least until then, and is otherwise left out of the average."""

    def __call__(self, outputs, r, delta):
        pred = outputs.squeeze(-1)
        event = delta.bool()
        event_error = (pred[event] - r[event]) ** 2
        censored_pred, censored_r = pred[~event], r[~event]
        under = censored_pred < censored_r
        censored_error = (censored_r[under] - censored_pred[under]) ** 2
        n = event.sum() + under.sum()
        return (event_error.sum() + censored_error.sum()) / n.clamp(min=1)


def masked_bce_loss(logits, y_bins, mask):
    """Failure NLL averaged per bin, used to select the epoch of Hazard and Hazard-CC."""
    per_bin = F.binary_cross_entropy_with_logits(logits, y_bins, reduction='none',
                                                 pos_weight=torch.ones(logits.shape[1], device=logits.device))
    per_bin_mean = (per_bin * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)
    return per_bin_mean.mean()


def competing_targets(y_bins, mask):
    """Targets of the failure and censoring heads, both evaluated on bins 0..k."""
    delta = y_bins.sum(dim=1)
    k = mask.sum(dim=1) - delta
    bins = torch.arange(y_bins.shape[1], device=y_bins.device)[None]
    at_k = bins == k[:, None]
    y_event = (at_k & (delta[:, None] == 1)).to(y_bins.dtype)
    y_censor = (at_k & (delta[:, None] == 0)).to(y_bins.dtype)
    mask_both = (bins <= k[:, None]).to(mask.dtype)
    return y_event, y_censor, mask_both


def _bce_sum(logits, targets, mask):
    return (F.binary_cross_entropy_with_logits(logits, targets, reduction='none') * mask).sum(dim=1)


class HazardLoss(Loss):
    """Hazard baseline"""

    components = ('failure NLL (per bin)', 'failure NLL (per sample)')

    def __init__(self):
        self.last_nll = self.last_aux = 0.0

    def __call__(self, outputs, y_bins, mask):
        y_event, _, mask_both = competing_targets(y_bins, mask)
        loss = _bce_sum(outputs, y_event, mask_both).mean()
        self.last_nll = masked_bce_loss(outputs, y_bins, mask).item()
        self.last_aux = loss.item()
        return loss


class HazardCCLoss(Loss):
    """Hazard-CC : 
        failure in bin k:    P(T = k) P(C > k) = h_T[k] prod_{j<k} (1 - h_T[j]) prod_{j<=k} (1 - h_C[j])
        censoring in bin k:  P(C = k) P(T > k) = h_C[k] prod_{j<k} (1 - h_C[j]) prod_{j<=k} (1 - h_T[j])
    The binary cross-entropy of both heads over bins, summed over bins and averaged over the batch.
    The failure term equals HazardLoss and does not depend on the censoring head, so the two methods differ
    only through the shared feature extractor. outputs = [failure logits | censoring logits]."""

    components = ('failure NLL (per bin)', 'censoring NLL (per sample)')

    def __init__(self):
        self.last_nll = self.last_aux = 0.0

    def __call__(self, outputs, y_bins, mask):
        n_bins = y_bins.shape[1]
        logits_event, logits_censor = outputs[:, :n_bins], outputs[:, n_bins:]
        y_event, y_censor, mask_both = competing_targets(y_bins, mask)
        event = _bce_sum(logits_event, y_event, mask_both)
        censor = _bce_sum(logits_censor, y_censor, mask_both)
        self.last_nll = masked_bce_loss(logits_event, y_bins, mask).item()
        self.last_aux = censor.mean().item()
        return (event + censor).mean()


def log_clayton_copula(log_u, log_v, theta):
    x, y = -theta * log_u, -theta * log_v
    m = torch.maximum(x, y)
    small = m <= 1
    xs, ys = x.clamp(max=1), y.clamp(max=1)
    ml = m.clamp(min=1)
    log_small = torch.log1p(torch.expm1(xs) + torch.expm1(ys))
    log_large = ml + torch.log(torch.exp(x.clamp(max=ml) - ml) + torch.exp(y.clamp(max=ml) - ml) - torch.exp(-ml))
    return -torch.where(small, log_small, log_large) / theta


def log_frank_copula(log_u, log_v, theta):
    log_theta = torch.log(theta)
    tiny = 1e-300

    def log_one_minus_exp_neg(log_x):  # log(1 - e^-x) from log x, ~ log x when x is tiny
        return torch.where(log_x > -30, torch.log(-torch.expm1(-torch.exp(log_x.clamp(min=-30)))), log_x)

    log_d = torch.log(-torch.expm1(-theta))
    w = log_one_minus_exp_neg(log_theta + log_u) + log_one_minus_exp_neg(log_theta + log_v) - log_d
    log_small = torch.where(w < -30, w, torch.log(-torch.log1p(-torch.exp(w.clamp(min=-30, max=-1e-6)))))

    u, v = torch.exp(log_u), torch.exp(log_v)
    t1 = -theta * u + torch.log(-torch.expm1(-(theta * -torch.expm1(log_u)).clamp(min=tiny)))
    t2 = -theta * v + torch.log(-torch.expm1(-(theta * u).clamp(min=tiny)))
    log_large = torch.log((log_d - torch.logaddexp(t1, t2)).clamp(min=tiny))
    return torch.where(w < -1, log_small, log_large) - log_theta
