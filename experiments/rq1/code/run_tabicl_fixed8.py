"""Run and verify the two Method 1 TabICL configurations on eight-year HRS pairs."""
import method1_local_storage as storage

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import cls_method1 as m
from run_cls_method1_local import digest

FIXED = m.ROOT.parent / 'data/processed/fixed_6y8y_v1'
OUT = m.ROOT / 'runs/cls/method1_tabicl_fixed8'
GPUS = {16: '1', 32: '0'}


def cohort():
    frames, spec = m.load_data(m.DATA)
    hrs = frames['HRS']
    features = spec['features']['feature_sets']['common_primary29']
    hrs = hrs.loc[hrs.outcome_survey_year.sub(hrs.baseline_survey_year).eq(8)].reset_index(drop=True)
    fixed = pd.read_csv(FIXED / 'HRS.csv.gz').query('prediction_horizon_years == 8')
    columns = ['person_id', 'household_id', 'cv_fold5', 'outcome_cognition27', *features]
    ids = hrs.set_index('pair_id')[columns].sort_index()
    pd.testing.assert_frame_equal(ids, fixed.set_index('pair_id')[columns].sort_index(), check_exact=True)
    assert len(hrs) == 10665 and hrs.person_id.nunique() == 5850 and hrs.pair_id.is_unique
    assert set(hrs.cv_fold5) == set(range(5)) and len(features) == 29
    assert hrs.groupby('household_id').cv_fold5.nunique().eq(1).all()
    assert hrs.groupby('person_id').cv_fold5.nunique().eq(1).all()
    return hrs, features


def fold_file(n, fold):
    return OUT / f'tabicl{n}_fold{fold}.csv.gz'


def worker(n):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(3)
    device = torch.cuda.get_device_name(0)
    print(device, flush=True)
    hrs, features = cohort()
    cfg = json.loads(m.CONFIG.read_text())
    params = {'n_estimators': n, 'batch_size': 8}
    for fold in sorted(hrs.cv_fold5.unique()):
        path = fold_file(n, fold)
        if path.exists():
            continue
        started = time.monotonic()
        test = hrs.loc[hrs.cv_fold5.eq(fold)]
        train = hrs.loc[hrs.cv_fold5.ne(fold)]
        model = m.FittedClassifier('tabicl', features, params, cfg['seed'], cfg['threads'])
        with threadpool_limits(limits=3):
            model.fit(train, train.outcome_cognition27.le(m.CUTOFF), m.pair_weights(train))
            prob = model.predict_proba(test)
        assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
        temp = path.with_suffix('.pending')
        pd.DataFrame({'pair_id': test.pair_id, 'prob': prob}).to_csv(temp, index=False, compression='gzip')
        temp.replace(path)
        del model
        print(f'fold {fold}: {len(test)} predictions, {time.monotonic()-started:.1f}s', flush=True)


def launch(n):
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=GPUS[n],
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='3')
    with (OUT / f'tabicl{n}.log').open('a', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-B', '-u', __file__, '--worker', str(n)], env=env,
                       cwd=m.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    hrs, features = cohort()
    files = [Path(__file__), Path(m.__file__), m.CONFIG, m.DATA, FIXED / 'HRS.csv.gz',
             storage.WEIGHTS, m.ROOT / 'part2_models/estimators.py', m.ROOT / 'stage2_config.json']
    contract = {'sha256': {p.name: digest(p) for p in files}, 'versions': m.versions(),
                'features': features, 'cutoff': m.CUTOFF, 'grid': m.TABICL_GRID}
    contract_path = OUT / 'run_contract.json'
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract
    else:
        contract_path.write_text(json.dumps(contract, indent=2))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(launch, GPUS))
    y = hrs.outcome_cognition27.le(m.CUTOFF)
    weights = m.pair_weights(hrs)
    metrics = []
    for n in GPUS:
        predictions = []
        for fold in range(5):
            part = pd.read_csv(fold_file(n, fold), float_precision='round_trip')
            assert part.pair_id.tolist() == hrs.loc[hrs.cv_fold5.eq(fold), 'pair_id'].tolist()
            predictions.append(part)
        combined = pd.concat(predictions).set_index('pair_id', verify_integrity=True)
        prob = combined.loc[hrs.pair_id, 'prob']
        assert len(combined) == len(hrs) and prob.between(0, 1).all()
        metrics.append({'n_estimators': n, 'AUROC': roc_auc_score(y, prob, sample_weight=weights),
                        'AUPRC': average_precision_score(y, prob, sample_weight=weights)})
    pd.DataFrame(metrics).to_csv(OUT / 'hrs_cv_results.csv', index=False)
    report = {'status': 'verified', 'horizon_survey_years': 8, 'hrs_pairs': len(hrs),
              'hrs_people': int(hrs.person_id.nunique()), 'household_folds': 5,
              'target_evaluated': False, 'metrics': metrics}
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=list(GPUS))
    args = parser.parse_args()
    if args.worker is None:
        main()
    else:
        worker(args.worker)
