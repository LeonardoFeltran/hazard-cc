from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

SETTING_COLS = [2, 3, 4]  # operating settings (altitude, Mach number, throttle resolver angle)
READOUT_COLS = list(range(5, 26))  # 21 sensors


def load_cmapss(dataset_id, data_dir):
    data_dir = Path(data_dir)
    train_x = pd.read_csv(data_dir / f'train_{dataset_id}.txt', sep=' ', header=None).drop([26, 27], axis=1)
    test_x = pd.read_csv(data_dir / f'test_{dataset_id}.txt', sep=' ', header=None).drop([26, 27], axis=1)
    test_y = pd.read_csv(data_dir / f'RUL_{dataset_id}.txt', sep=' ', header=None).drop([1], axis=1)
    return train_x, test_x, test_y


def compute_interest_cols(train_x, min_variance=1e-5, include_settings=True):
    candidates = (SETTING_COLS + READOUT_COLS) if include_settings else READOUT_COLS
    variance = train_x[candidates].var()
    return variance[variance > min_variance].index.to_list()


def operating_condition_ids(x):
    settings = x[SETTING_COLS].round(0) + 0.0  # -0.0 -> 0.0
    return settings.astype(str).agg('_'.join, axis=1)


def fit_condition_normalizer(train_x_subset, cols=READOUT_COLS):
    cond = operating_condition_ids(train_x_subset)
    grouped = train_x_subset[cols].astype('float64').groupby(cond)
    return grouped.mean(), grouped.std(ddof=0).replace(0.0, 1.0)


def apply_condition_normalizer(x, normalizer, cols=READOUT_COLS, scale=True):
    means, stds = normalizer
    cond = operating_condition_ids(x)
    unknown = set(cond) - set(means.index)
    if unknown:
        raise ValueError(f'operating conditions missing from the training data: {sorted(unknown)}')
    x = x.copy()
    centered = x[cols].astype('float64').to_numpy() - means.loc[cond].to_numpy()
    x[cols] = centered / stds.loc[cond].to_numpy() if scale else centered
    return x


def build_feature_scaler(train_x_subset, interest_cols):
    scaler = MinMaxScaler()
    scaler.fit(train_x_subset[interest_cols])
    return scaler


def apply_feature_scaler(x, interest_cols, scaler):
    x_scaled = x.copy()
    x_scaled.loc[:, interest_cols] = scaler.transform(x.loc[:, interest_cols])
    return x_scaled


def fit_zscore(df, cols):
    return df[cols].mean(), df[cols].std(ddof=0)


def apply_zscore(df, stats, clip=5.0):
    mean, std = stats
    df = df.copy()
    cols = list(mean.index)
    z = (df[cols] - mean) / std.where(std > 0, np.inf)
    df[cols] = z.clip(-clip, clip) if clip is not None else z
    return df


def build_train_targets(train_x):
    train_targets = train_x.groupby(0, as_index=False)[1].max()
    train_targets.columns = ['vehicle_id', 'T']
    return train_targets


def split_validation(train_targets, validation_fraction):
    """Validation units are drawn before censoring, so they are never censored."""
    n_total = train_targets.shape[0]
    n_val = round(validation_fraction * n_total)

    val_idx = np.random.choice(n_total, size=n_val, replace=False)
    is_val = np.zeros(n_total, dtype=bool)
    is_val[val_idx] = True

    val_targets = train_targets.loc[is_val].copy()
    val_targets['sort_T'] = val_targets['T']
    val_targets['delta'] = True
    val_targets['r'] = val_targets['T']

    remaining = train_targets.loc[~is_val].reset_index(drop=True)
    return remaining, val_targets


def apply_informative_censoring(train_targets, censoring_rate, window=None):
    """Censors round(censoring_rate * n) units at C ~ U{T - window, ..., T - 1}."""
    train_targets = train_targets.copy()
    n = train_targets.shape[0]
    n_censored = round(censoring_rate * n)

    censored_idx = np.random.choice(n, size=n_censored, replace=False)
    is_censored = np.zeros(n, dtype=bool)
    is_censored[censored_idx] = True

    sort_T = train_targets['T'].to_numpy().copy()
    T_censored = train_targets.loc[is_censored, 'T'].to_numpy()
    sort_T[is_censored] = [
        np.random.randint(1 if window is None else max(1, t - window), t) if t > 1 else t
        for t in T_censored
    ]

    train_targets['sort_T'] = sort_T
    train_targets['delta'] = train_targets['T'] <= train_targets['sort_T']
    train_targets['r'] = train_targets[['T', 'sort_T']].min(axis=1)
    return train_targets


def _independent_cuts(T, censoring_rate):
    """C ~ U{1, ..., c_max}, with c_max such that the expected rate of C < T is censoring_rate."""
    candidates = np.arange(1, 50 * T.max())
    expected_rate = np.minimum(T[:, None] - 1, candidates).mean(axis=0) / candidates
    c_max = candidates[np.argmin(np.abs(expected_rate - censoring_rate))]
    return np.random.randint(1, c_max + 1, size=len(T))


def apply_independent_censoring(train_targets, censoring_rate):
    if censoring_rate == 0:
        return apply_informative_censoring(train_targets, 0)
    train_targets = train_targets.copy()
    T = train_targets['T'].to_numpy()
    C = _independent_cuts(T, censoring_rate)

    train_targets['sort_T'] = np.where(C < T, C, T)
    train_targets['delta'] = train_targets['T'] <= train_targets['sort_T']
    train_targets['r'] = train_targets[['T', 'sort_T']].min(axis=1)
    return train_targets


def apply_mixed_censoring(train_targets, censoring_rate, informative_fraction, window):
    """Mixed censoring: round(pi * p * n) units censored close to failure, the others
    with independent censoring so that the total rate is p."""
    if censoring_rate == 0 or informative_fraction == 0:
        train_targets = apply_independent_censoring(train_targets, censoring_rate)
        cause = np.where(train_targets['delta'], 'failure', 'independent')
        return train_targets.assign(cause=cause)
    if informative_fraction == 1:
        train_targets = apply_informative_censoring(train_targets, censoring_rate, window=window)
        cause = np.where(train_targets['delta'], 'failure', 'informative')
        return train_targets.assign(cause=cause)

    train_targets = train_targets.copy()
    T = train_targets['T'].to_numpy()
    n = len(T)
    n_inf = round(informative_fraction * censoring_rate * n)
    informative = np.zeros(n, dtype=bool)
    informative[np.random.choice(n, size=n_inf, replace=False)] = True

    sort_T = T.copy()
    sort_T[informative] = [np.random.randint(max(1, t - window), t) if t > 1 else t for t in T[informative]]
    rest_rate = (censoring_rate * n - n_inf) / (n - n_inf)
    if rest_rate > 0:
        C = _independent_cuts(T[~informative], rest_rate)
        sort_T[~informative] = np.minimum(C, T[~informative])

    train_targets['sort_T'] = sort_T
    train_targets['delta'] = train_targets['T'] <= train_targets['sort_T']
    train_targets['r'] = train_targets[['T', 'sort_T']].min(axis=1)
    train_targets['cause'] = np.where(train_targets['delta'], 'failure',
                                      np.where(informative, 'informative', 'independent'))
    return train_targets
