"""方法一冠军模型和对照机器在 HRS 内部（交叉验证）AUROC 的 95% 误差范围。只用 HRS，不碰 NLSY79。

运行方法（在 part2 环境里）：
    python cls_hrs_ci.py

8 年：读 cls_method1.py 存在 runs/cls8/method1/progress/ 里的交叉验证预测。
4-16 年：早先的运行没存每个人的预测，这里按 cls_method1.py 同样的做法重跑冠军和对照机器的交叉验证，
        并核对重跑的 AUROC 和 selection.json 里记的一致。
误差范围：按家庭有放回地抽样（和 cls_evaluate.py 一样），次数读东阳配置的 bootstrap_repeats；
          AUROC 和选冠军时一样按 pair_weights 加权（每个人总权重相同）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cls_method1 import CONFIG, CUTOFF, DATA, REFERENCE_FEATURES, cross_validate, fixed_horizon
from part2_models.data import load_data, pair_weights

RUNS = {'8': (Path('runs/cls8/method1'), Path('runs/cls8/hrs_ci')),
        '4-16': (Path('runs/cls/method1'), Path('runs/cls/hrs_ci'))}


def progress_name(learner, params):
    return '__'.join([learner] + [f'{key}-{value}' for key, value in params.items()]) + '.csv.gz'


def cv_predictions(hrs, horizon, method1, selection, config):
    """冠军和对照机器每个人的 HRS 交叉验证预测。"""
    if horizon == '8':
        progress = method1 / 'progress'
        files = {'method1': progress / progress_name(selection['winner'], selection['params']),
                 'reference': progress / 'reference.csv.gz'}
        out = {}
        for name, path in files.items():
            saved = pd.read_csv(path)
            assert saved.pair_id.tolist() == hrs.pair_id.tolist(), 'Saved progress does not match the data'
            out[name] = saved.prob.to_numpy()
        return out
    print('4-16 年：重跑冠军和对照机器的 HRS 交叉验证……', flush=True)
    return {'method1': cross_validate(hrs, selection['features'], selection['winner'], selection['params'], config),
            'reference': cross_validate(hrs, REFERENCE_FEATURES, 'reference', {}, config)}


def main():
    config = json.loads(Path(CONFIG).read_text())
    frames, _ = load_data(DATA)
    for horizon, (method1, out) in RUNS.items():
        if (out / 'summary.json').exists():
            print(f'{out} 已经算过，跳过')
            continue
        selection = json.loads((method1 / 'selection.json').read_text())
        hrs = (fixed_horizon(frames['HRS']) if horizon == '8' else frames['HRS']).reset_index(drop=True)
        hrs['y'] = (hrs.outcome_cognition27 <= CUTOFF).astype(int)
        y = hrs.y.to_numpy()
        weights = pair_weights(hrs)
        probs = cv_predictions(hrs, horizon, method1, selection, config)
        point = {name: roc_auc_score(y, prob, sample_weight=weights) for name, prob in probs.items()}
        assert abs(point['method1'] - selection['hrs_cv_auroc']) < 1e-9, \
            f"HRS AUROC {point['method1']} does not match selection.json {selection['hrs_cv_auroc']}"

        households = hrs.household_id.to_numpy()
        groups = np.unique(households)
        members = [np.flatnonzero(households == group) for group in groups]
        rng = np.random.default_rng(config['seed'])
        draws = {'method1': [], 'reference': []}
        for _ in range(config['bootstrap_repeats']):
            ids = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
            for name, prob in probs.items():
                draws[name].append(roc_auc_score(y[ids], prob[ids], sample_weight=weights[ids]))
        rows = [{'model': name, 'learner': selection['winner'] if name == 'method1' else 'reference',
                 'AUROC': point[name], 'ci95_low': np.quantile(draws[name], .025),
                 'ci95_high': np.quantile(draws[name], .975)} for name in probs]
        difference = np.array(draws['method1']) - np.array(draws['reference'])
        rows.append({'model': 'method1 - reference', 'learner': '', 'AUROC': point['method1'] - point['reference'],
                     'ci95_low': np.quantile(difference, .025), 'ci95_high': np.quantile(difference, .975)})

        out.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows)
        table.to_csv(out / 'hrs_auroc_ci.csv', index=False)
        pd.DataFrame({'pair_id': hrs.pair_id, **{f'{name}_prob': prob for name, prob in probs.items()}}).to_csv(
            out / 'hrs_cv_predictions.csv.gz', index=False)
        (out / 'summary.json').write_text(json.dumps({
            'horizon_years': horizon, 'hrs_pairs': len(hrs), 'hrs_people': int(hrs.person_id.nunique()),
            'impaired_pairs': int(y.sum()), 'households': len(groups), 'winner': selection['winner'],
            'params': selection['params'], 'weights': 'pair_weights (each person equal total weight)',
            'bootstrap': 'Household resampling, percentile 95% interval',
            'bootstrap_repeats': config['bootstrap_repeats'], 'seed': config['seed']}, indent=2, ensure_ascii=False))
        print(f'\n{horizon} 年  HRS {len(hrs)} 对')
        print(table.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
