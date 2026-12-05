import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

BATCH_FILES = {1: '2017-05-12_batchdata_updated_struct_errorcorrect.mat',
               2: '2017-06-30_batchdata_updated_struct_errorcorrect.mat',
               3: '2018-04-12_batchdata_updated_struct_errorcorrect.mat'}
DROP = {'b1c8', 'b1c10', 'b1c12', 'b1c13', 'b1c22',  # batch 1: do not reach 80%
        'b3c37', 'b3c2', 'b3c23', 'b3c32', 'b3c42', 'b3c43'}  # batch 3: noisy channels
CARRY = {'b2c7': ('b1c0', 662), 'b2c8': ('b1c1', 981), 'b2c9': ('b1c2', 1060), 'b2c15': ('b1c3', 208),
         'b2c16': ('b1c4', 482)}  # batch-2 cell -> batch-1 cell it continues, cycles added to the life
SUMMARY_KEYS = ('IR', 'Tavg', 'Tmin', 'Tmax', 'chargetime')
TDLIN_FEATURES = ('Td_mean', 'Td_max', 'dTd_mean', 'dTd_std')
CYCLE_FEATURES = SUMMARY_KEYS + TDLIN_FEATURES
POLICY = ('C1', 'Q1', 'C2')
BLOCK = 5
REF_CYCLE = 10
N_TEST_CUTS = 5
TEST_SEED = 2019  # fixed draw of the test cells and cuts, independent of the experiment seed
TEST_FRACTION = 1 / 3


def parse_policy(policy):
    """'3.6C(80%)-3.6C' -> (3.6, 80.0, 3.6). Suffixes such as '-newstructure' are ignored and the 'C' of the
    second step is optional."""
    m = re.match(r'\s*([\d.]+)C\(([\d.]+)%\)-([\d.]+)C?(?:-|$)', policy)
    if m:
        return tuple(float(g) for g in m.groups())
    raise ValueError(f'unrecognized charging policy: {policy!r}')


def _read_batch(path, batch):
    import h5py
    cells = {}
    with h5py.File(path, 'r') as f:
        b = f['batch']
        for i in range(b['summary'].shape[0]):
            key = f'b{batch}c{i}'
            if key in DROP:
                continue
            s = f[b['summary'][i, 0]]
            summary = {k: np.hstack(s[k][0, :].tolist()).astype(float) for k in SUMMARY_KEYS}
            summary['cycle'] = np.hstack(s['cycle'][0, :].tolist()).astype(float)
            cyc = f[b['cycles'][i, 0]]
            tdlin = [np.asarray(f[cyc['Tdlin'][j, 0]][()], dtype=float).ravel() for j in range(cyc['Tdlin'].shape[0])]
            cells[key] = dict(cycle_life=float(np.ravel(f[b['cycle_life'][i, 0]][()])[0]),
                              policy=f[b['policy_readable'][i, 0]][()].tobytes()[::2].decode(),
                              summary=summary, tdlin=tdlin, batch=batch)
    return cells


def _merge_carry(cells):
    for k2, (k1, add) in CARRY.items():
        c1, c2 = cells[k1], cells.pop(k2)
        c1['cycle_life'] += add
        n1 = len(c1['summary']['cycle'])
        for k, v in c2['summary'].items():
            c1['summary'][k] = np.hstack([c1['summary'][k], v + n1 if k == 'cycle' else v])
        c1['tdlin'] = c1['tdlin'] + c2['tdlin']
    return cells


def cycle_table(cell):
    life = int(round(cell['cycle_life']))
    s = cell['summary']
    n = min(len(s['cycle']), len(cell['tdlin']))
    df = pd.DataFrame({k: s[k][:n] for k in SUMMARY_KEYS})
    df['cycle'] = np.arange(1, n + 1)
    ref_len = max((len(t) for t in cell['tdlin'][:n]), key=lambda L: sum(len(t) == L for t in cell['tdlin'][:n]))
    td = np.full((n, ref_len), np.nan)
    for j, t in enumerate(cell['tdlin'][:n]):
        if len(t) == ref_len:
            td[j] = t
    td[(td < 15) | (td > 60)] = np.nan
    ref = td[min(REF_CYCLE, n) - 1]
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        df['Td_mean'], df['Td_max'] = np.nanmean(td, 1), np.nanmax(td, 1)
        diff = td - ref
        df['dTd_mean'], df['dTd_std'] = np.nanmean(diff, 1), np.nanstd(diff, 1)
    df.loc[df.IR <= 0, 'IR'] = np.nan
    for c in ('Tavg', 'Tmin', 'Tmax'):
        df.loc[(df[c] < 15) | (df[c] > 60), c] = np.nan
    df.loc[(df.chargetime <= 0) | (df.chargetime > 60), 'chargetime'] = np.nan
    return df[df.cycle <= life].reset_index(drop=True)


def block_table(cell, key):
    """Blocks of BLOCK cycles (mean ignoring NaN), filled forward and then backward within the cell."""
    df = cycle_table(cell)
    df['block'] = (df.cycle - 1) // BLOCK + 1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        g = df.groupby('block')[list(CYCLE_FEATURES)].mean().reset_index()
    T = int(np.ceil(cell['cycle_life'] / BLOCK))
    g = g.set_index('block').reindex(range(1, T + 1)).ffill().bfill().reset_index()
    c1, q1, c2 = parse_policy(cell['policy'])
    return g.assign(cell=key, batch=cell['batch'], life_cycles=int(round(cell['cycle_life'])), policy=cell['policy'],
                    C1=c1, Q1=q1, C2=c2)[['cell', 'batch', 'block', 'life_cycles', 'policy', *CYCLE_FEATURES, *POLICY]]


def build_table(data_dir):
    cells = {}
    for batch, name in BATCH_FILES.items():
        cells.update(_read_batch(Path(data_dir) / name, batch))
    cells = _merge_carry(cells)
    return pd.concat([block_table(c, k) for k, c in cells.items()], ignore_index=True)


def input_columns():
    return list(CYCLE_FEATURES) + list(POLICY)


def cell_ids(table):
    keys = sorted(table.cell.unique(), key=lambda k: tuple(int(x) for x in re.findall(r'\d+', k)))
    return {k: i + 1 for i, k in enumerate(keys)}


def test_cells(table, fraction=TEST_FRACTION, seed=TEST_SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _, g in table.groupby('batch'):
        cells = sorted(g.cell.unique(), key=lambda k: int(k.split('c')[1]))
        out += list(rng.choice(cells, size=round(fraction * len(cells)), replace=False))
    return sorted(out)


def _unit_frame(table, cells, ids, cols):
    sub = table[table.cell.isin(cells)]
    return pd.concat([sub.cell.map(ids).rename(0), sub.block.rename(1), sub[cols]], axis=1).reset_index(drop=True)


def test_cuts(table, cells, cols, first, max_rul, n_cuts=N_TEST_CUTS, seed=TEST_SEED):
    """Each test cell gives n_cuts truncated prefixes, like the C-MAPSS test set."""
    rng = np.random.default_rng(seed + 1)
    frames, rows, unit = [], [], 0
    for cell in cells:
        g = table[table.cell == cell].sort_values('block')
        life = len(g)
        cuts = np.sort(rng.choice(np.arange(first, life), size=min(n_cuts, life - first), replace=False))
        for t in cuts:
            unit += 1
            part = g.iloc[:t]
            frames.append(pd.concat([pd.Series(unit, index=part.index, name=0), part.block.rename(1), part[cols]],
                                    axis=1))
            rows.append(dict(vehicle_id=unit, cell=cell, block=int(t), rul=int(life - t)))
    index = pd.DataFrame(rows)
    targets = pd.DataFrame(dict(vehicle_id=index.vehicle_id, r=index.block, delta=False,
                                T=np.minimum(index.rul, max_rul)))
    return pd.concat(frames, ignore_index=True), targets, index


def load_split(table_path, first_test_block, max_rul):
    table = pd.read_csv(table_path)
    cols, ids = input_columns(), cell_ids(table)
    test = test_cells(table)
    train = [c for c in ids if c not in test]
    test_x, test_targets, test_index = test_cuts(table, test, cols, first_test_block, max_rul)
    return dict(cols=cols, train_x=_unit_frame(table, train, ids, cols), test_x=test_x, test_targets=test_targets,
                test_index=test_index, test_cells=test, ids=ids)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the Severson block table from the three .mat files.')
    parser.add_argument('--data-dir', type=Path, default=Path('data/severson'))
    parser.add_argument('--out', type=Path, default=None, help='default: <data-dir>/severson_blocks.csv')
    args = parser.parse_args()
    out = args.out or args.data_dir / 'severson_blocks.csv'
    table = build_table(args.data_dir)
    table.to_csv(out, index=False)
    print(f'{len(table)} blocks of {table.cell.nunique()} cells -> {out}')
