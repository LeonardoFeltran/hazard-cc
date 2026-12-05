import math

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
        Two-layer LSTM over the history up to the landmark, followed by linear heads.
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0, attention='additive',
                 attention_size=32, censor_head=False):
        super().__init__()
        if attention not in ('none', 'additive'):
            raise ValueError(f"attention must be 'none' or 'additive', got {attention!r}")
        self.attention = attention
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        if attention == 'additive':
            self.att_proj = nn.Linear(hidden_size, attention_size)
            self.att_v = nn.Linear(attention_size, 1, bias=False)
        n_features = (1 if attention == 'none' else 2) * hidden_size + 1  # +1: landmark as a covariate
        self.fc = nn.Linear(n_features, output_size)
        self.censor_head = censor_head
        if censor_head:
            self.fc_censor = _linear_with_own_rng(n_features, output_size)

    def forward(self, x, lengths, landmark):
        # padding is at the end, so the output at lengths - 1 is the last real cycle
        out = self.lstm(x)[0]
        lengths = lengths.to(x.device)
        last = out[torch.arange(x.shape[0], device=x.device), lengths - 1]
        features = [last]
        if self.attention == 'additive':
            scores = self.att_v(torch.tanh(self.att_proj(out))).squeeze(-1)  # (B, L)
            valid = torch.arange(out.shape[1], device=x.device)[None] < lengths[:, None]
            alpha = torch.softmax(scores.masked_fill(~valid, float('-inf')), dim=1)
            features.insert(0, torch.einsum('bl,blh->bh', alpha, out))
        z = torch.cat(features + [landmark.unsqueeze(1)], dim=1)
        if self.censor_head:
            return torch.cat([self.fc(z), self.fc_censor(z)], dim=1)
        return self.fc(z)


# the censoring head has its own generator, so Hazard and Hazard-CC start from the same weights
def _linear_with_own_rng(in_features, out_features, seed_offset=0x5EED):
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(in_features, out_features)
    generator = torch.Generator().manual_seed((torch.initial_seed() + seed_offset) % 2 ** 63)
    with torch.no_grad():
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
    return layer


def expected_rul(logits, bin_width, eps=1e-7):
    """RUL = bin_width * sum_k S[k]."""
    hazards = torch.sigmoid(logits).clamp(min=eps, max=1 - eps)
    survival = torch.cumprod(1 - hazards, dim=1)
    return bin_width * survival.sum(dim=1), survival
