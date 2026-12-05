import math

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class UnitDataset(Dataset):

    def __init__(self, x, y, feature_columns, max_rul, min_landmark=5, min_rul=3, landmarks_per_unit=20):
        self.feature_columns = feature_columns
        self.max_rul = max_rul
        self.min_landmark = min_landmark
        self.min_rul = min_rul
        self.landmarks_per_unit = landmarks_per_unit
        self.groups = {n: df.sort_values(1, ignore_index=True) for (n, df) in x.groupby(0)}
        self.r = {n: df['r'] for (n, df) in y.groupby('vehicle_id')}
        self.delta = {n: df['delta'] for (n, df) in y.groupby('vehicle_id')}
        self.t = {n: df['T'] for (n, df) in y.groupby('vehicle_id')}
        self.unit_ids = list(self.r.keys())

    def __len__(self):
        return len(self.unit_ids)

    def __getitem__(self, idx):
        unit = self.unit_ids[idx]
        r = self.r[unit].iloc[0]
        sequence = self.groups[unit]
        window = sequence.loc[sequence[1] <= r, self.feature_columns]
        return (
            torch.tensor(window.values, dtype=torch.float32),
            torch.tensor(r / self.max_rul, dtype=torch.float32),
            torch.tensor(self.delta[unit].iloc[0], dtype=torch.float32),
            torch.tensor(self.t[unit].iloc[0], dtype=torch.float32),
        )


def test_collate_fn(batch):
    sequences, landmark, delta, true_rul = zip(*batch)
    lengths = torch.tensor([seq.shape[0] for seq in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True)
    return padded, lengths, torch.stack(landmark), torch.stack(delta), torch.stack(true_rul)


class LandmarkLoader:
    """Batches of landmarked examples built directly on the device."""

    def __init__(self, dataset, batch_size, shuffle, device, kind='regression', bin_width=None, n_bins=None):
        if kind not in ('regression', 'hazard'):
            raise ValueError(f"kind must be 'regression' or 'hazard', got {kind!r}")
        self.batch_size, self.shuffle, self.kind = batch_size, shuffle, kind
        self.device = torch.device(device)
        ids = dataset.unit_ids
        lengths = []
        for unit in ids:
            cycles = dataset.groups[unit][1].to_numpy()
            if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
                raise ValueError(f'unit {unit}: cycles must be contiguous from 1')
            lengths.append(len(cycles))
        series = np.zeros((len(ids), max(lengths), len(dataset.feature_columns)), np.float32)
        for i, unit in enumerate(ids):
            series[i, :lengths[i]] = dataset.groups[unit][dataset.feature_columns].to_numpy(np.float32)
        self.series = torch.from_numpy(series).to(self.device)
        self.n_cycles = series.shape[1]
        values = lambda d: torch.tensor([float(d[u].iloc[0]) for u in ids], device=self.device)
        self.r, self.delta = values(dataset.r), values(dataset.delta)
        self.n_units = len(ids)
        self.n_items = len(ids) * dataset.landmarks_per_unit
        self.min_landmark, self.min_rul, self.max_rul = dataset.min_landmark, dataset.min_rul, dataset.max_rul
        self.bin_width, self.n_bins = bin_width, n_bins
        self.generator = torch.Generator(device=self.device).manual_seed(int(np.random.randint(2 ** 31)))

    def __len__(self):
        return math.ceil(self.n_items / self.batch_size)

    def _sample_landmarks(self, r):
        low = torch.full_like(r, float(self.min_landmark))
        high = r - self.min_rul
        fixed = torch.minimum(low, r).clamp(min=1)
        u = torch.rand(r.shape, device=self.device, generator=self.generator)
        drawn = low + torch.floor(u * (high - low + 1))
        return torch.where(high <= low, fixed, drawn)

    def _batch(self, units, landmarks):
        r, delta = self.r[units], self.delta[units]
        lengths = landmarks.long()
        max_len = int(lengths.max())
        steps = torch.arange(max_len, device=self.device)
        valid = steps[None] < lengths[:, None]
        pos = steps[None].expand(len(units), -1).clamp(max=self.n_cycles - 1)
        x = self.series[units[:, None], pos] * valid[..., None]

        residual = (r - landmarks).clamp(max=self.max_rul)
        landmark_scaled = landmarks / self.max_rul
        if self.kind == 'regression':
            return x, lengths, residual / self.max_rul, delta, landmark_scaled

        k_star = torch.floor(residual / self.bin_width).long().clamp(0, self.n_bins - 1)
        bins = torch.arange(self.n_bins, device=self.device)[None]
        event = delta.bool()[:, None]
        y_bins = ((bins == k_star[:, None]) & event).float()
        mask = ((bins < k_star[:, None]) | ((bins == k_star[:, None]) & event)).float()
        return x, lengths, y_bins, mask, landmark_scaled

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(self.n_items, device=self.device, generator=self.generator)
        else:
            order = torch.arange(self.n_items, device=self.device)
        units = order % self.n_units
        landmarks = self._sample_landmarks(self.r[units])
        for b in range(0, self.n_items, self.batch_size):
            yield self._batch(units[b:b + self.batch_size], landmarks[b:b + self.batch_size])
