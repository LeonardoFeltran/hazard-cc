import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import evaluation
from .losses import Loss, log_clayton_copula, log_frank_copula

FAMILIES = ('clayton', 'frank', 'neural')
COPULA_LR = {'clayton': 1e-3, 'frank': 1e-3, 'neural': 1e-4}
LOG_F_FLOOR = math.log(1e-20)
S_CLAMP = (1e-3, 1 - 1e-3)


class DiracPhi(nn.Module):

    def __init__(self, widths=(100, 100), lc_w_range=(0.0, 1.0), shift_w_range=(0.0, 2.0)):
        super().__init__()
        self.shift_raw = nn.ParameterList(
            [nn.Parameter(torch.empty(w, dtype=torch.float64).uniform_(*shift_w_range)) for w in widths])
        outs = list(widths[1:]) + [1]
        self.lc_raw = nn.ParameterList(
            [nn.Parameter(torch.empty(o, w, dtype=torch.float64).uniform_(*lc_w_range)) for w, o in zip(widths, outs)])

    def forward(self, t):
        shape, t = t.shape, t.reshape(-1, 1).double()
        state = torch.exp(-t * torch.exp(self.shift_raw[0])[None])
        for ell in range(1, len(self.shift_raw)):
            state = (state @ torch.softmax(self.lc_raw[ell - 1], dim=1).T) * torch.exp(-t * torch.exp(self.shift_raw[ell])[None])
        return (state @ torch.softmax(self.lc_raw[-1], dim=1).T).reshape(shape)

    def with_derivative(self, t):
        with torch.enable_grad():  # validation runs under no_grad and still needs phi'
            if not t.requires_grad:
                t = t.detach().requires_grad_(True)
            value = self(t)
            return value, torch.autograd.grad(value.sum(), t, create_graph=True)[0]

    def inverse(self, log_y, max_iter=200, tol=1e-12):
        with torch.enable_grad():
            t = torch.zeros_like(log_y)
            for _ in range(max_iter):
                value, deriv = self.with_derivative(t.detach().requires_grad_(True))
                gap = torch.log(value) - log_y.detach()
                if gap.abs().max() < tol:
                    break
                t = (t.detach() - gap * value / deriv).detach().clamp(min=0.0)
            t = t.detach()
            value, deriv = self.with_derivative(t.clone().requires_grad_(True))
            return t - (torch.log(value) - log_y) * (value / deriv).detach()

    def kendall_tau(self, n_grid=2000):
        with torch.no_grad():
            u = torch.linspace(1e-5, 1 - 1e-5, n_grid, dtype=torch.float64, device=self.shift_raw[0].device)
            t = self.inverse(torch.log(u))
        _, deriv = self.with_derivative(t.detach().clone())
        return (1 + 4 * torch.trapezoid((t * deriv).detach(), u)).item()


def log_archimedean_terms(phi, log_u, log_v):
    with torch.enable_grad():
        a, b = phi.inverse(log_u), phi.inverse(log_v)
        value, d_sum = phi.with_derivative(a + b)
        _, d_a = phi.with_derivative(a)
        _, d_b = phi.with_derivative(b)
        log_d_sum = torch.log(-d_sum)
        return log_d_sum - torch.log(-d_a), log_d_sum - torch.log(-d_b), torch.log(value)


class WeibullCopulaModel(nn.Module):

    def __init__(self, make_net, family, theta_init=5.0, mu_init=1.0, sigma_init=1.0,
                 theta_grad_scale=1000.0, theta_grad_clip=0.1, theta_min=1e-3, theta_max=100.0):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f'family must be one of {FAMILIES}, got {family!r}')
        self.family = family
        self.event_net = make_net()
        self.censor_net = make_net()
        self.mu = nn.Parameter(torch.full((2,), float(mu_init)))
        self.sigma = nn.Parameter(torch.full((2,), float(sigma_init)))
        self.theta_min, self.theta_max = theta_min, theta_max
        self.copula_theta = None
        self.phi = DiracPhi() if family == 'neural' else None
        if family in ('clayton', 'frank'):
            self.copula_theta = nn.Parameter(torch.tensor(float(theta_init)))
            self.copula_theta.register_hook(
                lambda g: (g * theta_grad_scale).clamp(-theta_grad_clip, theta_grad_clip))

    def copula_parameters(self):
        if self.copula_theta is not None:
            return [self.copula_theta]
        return list(self.phi.parameters())

    def forward(self, x, lengths, landmark):
        if self.copula_theta is not None:
            with torch.no_grad():  # an optimizer step can move theta out of its range
                self.copula_theta.clamp_(self.theta_min, self.theta_max)
        g = torch.cat([self.event_net(x, lengths, landmark), self.censor_net(x, lengths, landmark)], dim=1)
        n = g.shape[0]
        theta = self.copula_theta if self.copula_theta is not None else g.new_zeros(())
        return torch.cat([g + self.mu, self.sigma.expand(n, 2), theta.expand(n, 1)], dim=1)


def weibull_log_survival_density(t, loc, sigma):
    log_t = torch.log(t)
    z = ((log_t - loc) / torch.exp(sigma)).clamp(max=50.0)
    log_s = -torch.exp(z)
    return log_s, log_s + z - log_t - sigma


def log_copula_partial(family, log_u, log_v, theta):
    if family == 'clayton':
        return (theta + 1) * (log_clayton_copula(log_u, log_v, theta) - log_u)
    if family == 'frank':
        u, v = torch.exp(log_u), torch.exp(log_v)
        t1 = -theta * u + torch.log(-torch.expm1(-(theta * -torch.expm1(log_u)).clamp(min=1e-300)))
        t2 = -theta * v + torch.log(-torch.expm1(-(theta * u).clamp(min=1e-300)))
        log_b = torch.log(-torch.expm1(-(theta * v).clamp(min=1e-300)))
        return -theta * u + log_b - torch.logaddexp(t1, t2)
    raise ValueError(f'no closed-form derivative for family {family!r}')


class WeibullCopulaLoss(Loss):

    components = ('failure NLL (marginal)', 'joint NLL (copula)')

    def __init__(self, family, horizon=1.0):
        if family not in FAMILIES:
            raise ValueError(f'family must be one of {FAMILIES}, got {family!r}')
        self.family = family
        self.horizon = horizon
        self.last_nll = self.last_aux = 0.0
        self.last_theta = float('nan')
        self.phi = None  # 'neural' family: the model's generator, set when the model is built

    def history_extra(self):
        if self.family == 'neural':
            return {'copula_tau': self.phi.kendall_tau()}
        return {'copula_theta': self.last_theta}

    def log_joint_terms(self, log_s_t, log_s_c, theta):
        lo, hi = math.log(S_CLAMP[0]), math.log(S_CLAMP[1])
        log_u, log_v = log_s_t.clamp(lo, hi), log_s_c.clamp(lo, hi)
        if self.family == 'neural':
            return log_archimedean_terms(self.phi, log_u, log_v)
        log_c = (log_clayton_copula if self.family == 'clayton' else log_frank_copula)(log_u, log_v, theta)
        return (log_copula_partial(self.family, log_u, log_v, theta),
                log_copula_partial(self.family, log_v, log_u, theta), log_c)

    def __call__(self, outputs, t, delta):
        o = outputs.double()
        t = t.double().clamp(min=1e-6)
        delta = delta.double()
        theta = o[0, 4]
        at_horizon = t >= self.horizon - 1e-6
        log_s_t, log_f_t = weibull_log_survival_density(t, o[:, 0], o[:, 2])
        log_s_c, log_f_c = weibull_log_survival_density(t, o[:, 1], o[:, 3])
        log_f_t, log_f_c = log_f_t.clamp(min=LOG_F_FLOOR), log_f_c.clamp(min=LOG_F_FLOOR)
        d_u, d_v, log_c = self.log_joint_terms(log_s_t, log_s_c, theta)

        log_lik = torch.where(delta > 0, log_f_t + d_u, log_f_c + d_v)
        log_lik = torch.where(at_horizon, log_c, log_lik)
        nll = -log_lik.mean()
        marginal = -torch.where((delta > 0) & ~at_horizon, log_f_t, log_s_t).mean()

        self.last_nll = marginal.item()
        self.last_aux = nll.item()
        self.last_theta = theta.item()
        return nll.float()


def restricted_mean(loc, sigma, horizon, n_grid=1000):
    t = torch.linspace(0, horizon, n_grid + 1, dtype=torch.float64, device=loc.device)[None, 1:]
    z = ((torch.log(t) - loc.double()[:, None]) / torch.exp(sigma.double()[:, None])).clamp(max=50.0)
    s = torch.cat([torch.ones_like(z[:, :1]), torch.exp(-torch.exp(z))], dim=1)
    return torch.trapezoid(s, dx=horizon / n_grid, dim=1)


def evaluate_weibull(model, test_loader, max_rul, device):
    model.eval()
    preds, true, outs = [], [], []
    with torch.no_grad():
        for x, lengths, landmark, _delta, true_rul in test_loader:
            o = model(x.to(device), lengths, landmark.to(device))
            preds.extend((max_rul * restricted_mean(o[:, 0], o[:, 2], 1.0)).cpu().numpy())
            true.extend(true_rul.numpy())
            outs.append(o.cpu().numpy())
    outs = np.concatenate(outs)
    predictions = pd.DataFrame({'vehicle_id': test_loader.dataset.unit_ids, 'true_rul': true, 'pred_rul': preds,
                                'event_loc': outs[:, 0], 'censor_loc': outs[:, 1], 'event_sigma': outs[:, 2],
                                'censor_sigma': outs[:, 3], 'copula_theta': outs[:, 4]})
    return evaluation.rmse(true, preds), evaluation.cmapss_score(true, preds), predictions
