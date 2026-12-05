"""Train and evaluate the methods for every (censoring rate, seed) of a config file.

Example:
    python run_experiments.py --config configs/cmapss.yaml --dataset FD001 --pi 1.0
"""
import argparse
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from hazardcc import copulas, data, evaluation, severson
from hazardcc.datasets import LandmarkLoader, UnitDataset, test_collate_fn
from hazardcc.methods import METHODS
from hazardcc.models import LSTMModel
from hazardcc.training import train_with_early_stopping

_worker_position = None


def _init_worker(position_counter, position_lock, tqdm_lock):
    global _worker_position
    with position_lock:
        _worker_position = position_counter.value
        position_counter.value += 1
    tqdm.set_lock(tqdm_lock)


def prepare_data(config, seed):
    data_cfg, model_cfg = config['data'], config['model']
    max_rul = model_cfg['max_rul']
    if data_cfg['source'] == 'cmapss':
        train_x, test_x, test_y = data.load_cmapss(data_cfg['dataset_id'], data_cfg['data_dir'])
    elif data_cfg['source'] == 'severson':
        split = severson.load_split(data_cfg['table'], model_cfg['min_landmark'], max_rul)
        train_x = split['train_x']
    else:
        raise ValueError(f"unknown data.source {data_cfg['source']!r} (use 'cmapss' or 'severson')")
    train_targets = data.build_train_targets(train_x)

    np.random.seed(seed)
    train_targets, val_targets = data.split_validation(train_targets, config['validation_fraction'])
    return train_x, train_targets, val_targets, (test_x, test_y) if data_cfg['source'] == 'cmapss' else split


def scale(config, train_x, train_targets, val_targets, test):
    data_cfg, max_rul = config['data'], config['model']['max_rul']
    train_ids = train_x[0].isin(train_targets['vehicle_id'])
    val_ids = train_x[0].isin(val_targets['vehicle_id'])
    if data_cfg['source'] == 'severson':
        cols = test['cols']
        stats = data.fit_zscore(train_x.loc[train_ids], cols)
        clip = data_cfg.get('zscore_clip', 5.0)
        train_scaled = data.apply_zscore(train_x, stats, clip)
        val_scaled = data.apply_zscore(train_x.loc[val_ids], stats, clip)
        test_scaled = data.apply_zscore(test['test_x'], stats, clip)
        test_targets = test['test_targets']
        return cols, train_scaled, val_scaled, test_scaled, test_targets

    # C-MAPSS: z-score per operating condition, then MinMax
    test_x, test_y = test
    normalizer = data.fit_condition_normalizer(train_x.loc[train_ids])
    selection_x = data.apply_condition_normalizer(train_x, normalizer, scale=False)
    train_x = data.apply_condition_normalizer(train_x, normalizer)
    test_x = data.apply_condition_normalizer(test_x, normalizer)
    cols = data.compute_interest_cols(selection_x, include_settings=True)
    train_x[cols] = train_x[cols].astype('float64')
    test_x[cols] = test_x[cols].astype('float64')
    scaler = data.build_feature_scaler(train_x.loc[train_x[0].isin(train_targets['vehicle_id'])], cols)
    train_scaled = data.apply_feature_scaler(train_x, cols, scaler)
    val_scaled = data.apply_feature_scaler(train_x.loc[train_x[0].isin(val_targets['vehicle_id'])], cols, scaler)
    test_scaled = data.apply_feature_scaler(test_x, cols, scaler)
    last_cycle = test_x.groupby(0)[1].max()
    test_targets = pd.DataFrame({'vehicle_id': last_cycle.index, 'r': last_cycle.values, 'delta': False,
                                 'T': np.minimum(test_y[0].values, max_rul)})
    return cols, train_scaled, val_scaled, test_scaled, test_targets


def run_single_job(config, censoring_rate, seed, run_dir=None, methods=None):
    exe = config['execution']
    if exe['device'] == 'cpu':
        torch.set_num_threads(exe.get('threads_per_worker', 1))
    device = torch.device(exe['device'])
    model_cfg, train_cfg = config['model'], config['training']
    max_rul, bin_width = model_cfg['max_rul'], model_cfg['bin_width']
    n_bins = math.ceil(max_rul / bin_width)
    methods = methods or config['methods']

    train_x, train_targets, val_targets, test = prepare_data(config, seed)
    train_targets = data.apply_mixed_censoring(train_targets, censoring_rate, config['informative_fraction'],
                                               window=config['censoring_window'])
    job_dir = None if run_dir is None else Path(run_dir) / f'censoring_{censoring_rate}' / f'seed_{seed}'
    if job_dir is not None:
        job_dir.mkdir(parents=True, exist_ok=True)
        train_targets.to_csv(job_dir / 'train_targets.csv', index=False)
        if config['data']['source'] == 'severson':
            test['test_index'].to_csv(job_dir / 'test_prefixes.csv', index=False)

    cols, train_scaled, val_scaled, test_scaled, test_targets = scale(config, train_x, train_targets,
                                                                       val_targets, test)
    failed = train_targets.loc[train_targets['delta'], 'vehicle_id']
    failed_x, failed_targets = (train_scaled.loc[train_scaled[0].isin(failed)],
                                train_targets.loc[train_targets['vehicle_id'].isin(failed)])

    unit_kwargs = dict(feature_columns=cols, max_rul=max_rul, min_landmark=model_cfg['min_landmark'],
                       min_rul=model_cfg['min_rul'], landmarks_per_unit=model_cfg['landmarks_per_unit'])
    batch_size = train_cfg['batch_size']

    def loader(x, targets, shuffle, kind):
        return LandmarkLoader(UnitDataset(x, targets, **unit_kwargs), batch_size, shuffle, device, kind=kind,
                              bin_width=bin_width, n_bins=n_bins)

    # same validation landmarks for every regression and copula method
    val_loader = loader(val_scaled, val_targets, shuffle=False, kind='regression')
    val_state = val_loader.generator.get_state()
    test_dataset = UnitDataset(test_scaled, test_targets, feature_columns=cols, max_rul=max_rul)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=test_collate_fn)

    def new_extractor(output_size, censor_head=False):
        return LSTMModel(len(cols), model_cfg['hidden_size'], model_cfg['num_layers'], output_size=output_size,
                         dropout=model_cfg['dropout'], attention=model_cfg['attention'],
                         attention_size=model_cfg['attention_size'], censor_head=censor_head)

    position = None if _worker_position is None else _worker_position + 1
    timestamp = datetime.now().isoformat(timespec='seconds')
    results = []
    for name in methods:
        method = METHODS[name]
        row = dict(timestamp=timestamp, dataset=config['data']['dataset_id'], pi=config['informative_fraction'],
                   censoring_rate=censoring_rate, seed=seed, method=name)
        if method.events_only and not train_targets['delta'].any():
            results.append(dict(row, rmse=np.nan, score=np.nan))  # every training unit is censored
            continue

        # every method starts from the same seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        x, targets = (failed_x, failed_targets) if method.events_only else (train_scaled, train_targets)
        kind = 'hazard' if method.kind == 'hazard' else 'regression'
        loss_fn = method.make_loss()
        train_loader = loader(x, targets, shuffle=True, kind=kind)
        if method.kind == 'hazard':
            method_val_loader = loader(val_scaled, val_targets, shuffle=False, kind='hazard')
        else:
            method_val_loader = val_loader
            val_loader.generator.set_state(val_state)

        if method.kind == 'copula':
            model = copulas.WeibullCopulaModel(lambda: new_extractor(1), method.copula_family).to(device)
            loss_fn.phi = model.phi
            copula_params = model.copula_parameters()
            rest = [p for p in model.parameters() if all(p is not q for q in copula_params)]
            optimizer = torch.optim.Adam(
                [{'params': rest}, {'params': copula_params, 'lr': copulas.COPULA_LR[method.copula_family]}],
                lr=model_cfg['learning_rate'])
        else:
            model = new_extractor(n_bins if method.kind == 'hazard' else 1, method.censor_head).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg['learning_rate'])

        model, history = train_with_early_stopping(
            model, optimizer, loss_fn, train_loader, method_val_loader, epochs=train_cfg['epochs'],
            patience=train_cfg['patience'], device=device, min_epochs=train_cfg['min_epochs'],
            select_on=method.select_on, desc=f'rate={censoring_rate} seed={seed} {name}', position=position)

        if method.kind == 'copula':
            rmse, score, predictions = copulas.evaluate_weibull(model, test_loader, max_rul, device)
        elif method.kind == 'hazard':
            rmse, score, predictions = evaluation.evaluate_hazard(model, test_loader, bin_width, device)
        else:
            rmse, score, predictions = evaluation.evaluate_regression(model, test_loader, max_rul, device)
        if job_dir is not None:
            out = job_dir / name
            out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out / 'best_model.pt')
            pd.DataFrame(history).to_csv(out / 'learning_curve.csv', index=False)
            predictions.to_csv(out / 'test_predictions.csv', index=False)
        results.append(dict(row, rmse=rmse, score=score))
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset', help='C-MAPSS subset (FD001, FD002, FD003, FD004); overrides data.dataset_id')
    parser.add_argument('--pi', type=float, help='informative fraction; overrides informative_fraction')
    parser.add_argument('--rates', type=float, nargs='+', help='censoring rates; overrides censoring_rates')
    parser.add_argument('--seeds', type=int, nargs='+', help='overrides seeds')
    parser.add_argument('--methods', nargs='+', choices=list(METHODS), help='overrides methods')
    parser.add_argument('--workers', type=int, help='parallel jobs; overrides execution.max_workers')
    parser.add_argument('--device', help="'cuda' or 'cpu'; overrides execution.device")
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    overrides = {('data', 'dataset_id'): args.dataset, ('informative_fraction',): args.pi,
                 ('censoring_rates',): args.rates, ('seeds',): args.seeds, ('methods',): args.methods,
                 ('execution', 'max_workers'): args.workers, ('execution', 'device'): args.device}
    for keys, value in overrides.items():
        if value is not None:
            target = config
            for k in keys[:-1]:
                target = target[k]
            target[keys[-1]] = value
    unknown = set(config['methods']) - set(METHODS)
    if unknown:
        raise ValueError(f'unknown methods {sorted(unknown)}; options: {list(METHODS)}')

    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = args.runs_dir / f"{stamp}_{config['data']['dataset_id']}_pi{config['informative_fraction']:g}"
    run_dir.mkdir(parents=True)
    with open(run_dir / 'config.yaml', 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)
    results_path = run_dir / 'results.csv'

    jobs = [(rate, seed) for rate in config['censoring_rates'] for seed in config['seeds']]
    workers = config['execution']['max_workers']
    print(f"{len(jobs)} jobs, methods={config['methods']}, workers={workers}, "
          f"device={config['execution']['device']}\nOutputs in {run_dir}")

    start = time.time()
    tqdm_lock = mp.RLock()
    tqdm.set_lock(tqdm_lock)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(mp.Value('i', 0), mp.Lock(), tqdm_lock)) as executor:
        futures = {executor.submit(run_single_job, config, rate, seed, run_dir): (rate, seed) for rate, seed in jobs}
        with tqdm(total=len(jobs), unit='job', position=0) as bar:
            for future in as_completed(futures):
                rate, seed = futures[future]
                try:
                    results = future.result()
                except Exception as exc:
                    tqdm.write(f'[FAILED] rate={rate} seed={seed}: {exc!r}')
                    bar.update(1)
                    continue
                df = pd.DataFrame(results)
                df.to_csv(results_path, mode='a', header=not results_path.exists(), index=False)
                tqdm.write(f'rate={rate} seed={seed}: ' + ' | '.join(
                    f"{r['method']} rmse={r['rmse']:.2f}" for r in results))
                bar.update(1)
    print(f'Done in {time.time() - start:.0f} s. Results in {results_path}')


if __name__ == '__main__':
    main()
