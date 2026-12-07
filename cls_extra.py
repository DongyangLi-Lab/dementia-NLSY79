"""学姐计划文档里"建议加"的三项补充分析（是/否版本）。只当补充，原来的结果文件都不动，另存到 runs/cls8/extra/。

运行方法（在 part2 环境里，先跑完 cls_evaluate.py、cls_evaluate_4_16.py、score8_evaluate.py）：
    python cls_extra.py --rehearsal   # 彩排：把真实结局打乱后试跑，只检查脚本能不能跑通
    python cls_extra.py               # 正式对答案。只跑一次

1. 方法一的校准（文档：方法一第 6 条"建议加上校准情况（calibration-in-the-large 和 calibration slope）"）
   在全部 NLSY79 上，对 8 年和 4-16 年的冠军及对照机器：
   - 平均预测概率 vs 实际受损比例
   - calibration-in-the-large：logit(实际) = a + logit(预测)，斜率固定为 1 时的截距 a；0 = 整体不偏高不偏低，
     负数 = 预测整体偏高
   - calibration slope：logit(实际) = a + b * logit(预测) 里的 b；1 = 理想，小于 1 = 预测太极端
   分数版本（8 年）另列东阳 evaluation.metrics 里的线性校准截距和斜率（实际分数 = a + b * 预测分数）。
2. 方法二的"只用 S"对照（文档：方法二第 3 条"建议再加两个对照：只用 S；只用 X_c + 基线认知"）
   S_only = 只用 S_prob 一个变量。"只用 X_c + 基线认知"就是原来的模型 C（29 个共有变量里有基线认知），不用另做。
   做法和 cls_evaluate.py 完全相同：交叉验证用同样的分法（核对每个人分到的份相同），锁住的 224 人照 cls_method2.py。
3. 主要比较（B_prob 对 A）的 NRI 和 IDI（文档：方法二第 5 条"可以补充 NRI 和 IDI"）
   直接用 cls_evaluate.py 存下的预测，不重新训练。
   - NRI 用已经定好的阈值（每个训练部分里按 F1 最高定的）把人判成受损/不受损，看换成 B 后：
     受损的人里，被改判"受损"的比例 - 被改判"不受损"的比例（NRI_events），加上
     没受损的人里，被改判"不受损"的比例 - 被改判"受损"的比例（NRI_nonevents）
     文档没有指定哪一种 NRI，这里用已有阈值，不另挑切点。
   - IDI = (B - A 在受损的人里平均概率的变化) - (B - A 在没受损的人里平均概率的变化)，越大说明 B 把两类人分得越开
误差范围：按家庭有放回地抽样，次数读东阳配置的 bootstrap_repeats，取 2.5% 和 97.5% 分位数。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cls_evaluate import CV_FOLDS, CV_REPEATS, corrected_t_test, evaluate, train_and_predict
from cls_method1 import CONFIG, CUTOFF, DATA, HORIZON, fixed_horizon
from part2_models.data import TARGET, load_data
from part2_models.evaluation import metrics as score_metrics
from sklearn.model_selection import StratifiedGroupKFold


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logistic_fit(y, x, offset):
    """不加惩罚的逻辑回归（牛顿法）：logit(P(y=1)) = offset + x @ beta。"""
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(offset + x @ beta)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def calibration(y, prob):
    lp = logit(prob)
    ones = np.ones((len(y), 1))
    return {'mean_predicted': float(np.mean(prob)), 'observed_rate': float(np.mean(y)),
            'calibration_in_the_large': float(logistic_fit(y, ones, lp)[0]),
            'calibration_slope': float(logistic_fit(y, np.column_stack([ones, lp]), 0.0)[1])}


def reclassification(y, a_prob, a_label, b_prob, b_label):
    events, nonevents = y == 1, y == 0
    up, down = (b_label > a_label), (b_label < a_label)
    nri_events = up[events].mean() - down[events].mean()
    nri_nonevents = down[nonevents].mean() - up[nonevents].mean()
    idi = (b_prob[events].mean() - a_prob[events].mean()) - (b_prob[nonevents].mean() - a_prob[nonevents].mean())
    return {'NRI': nri_events + nri_nonevents, 'NRI_events': nri_events, 'NRI_nonevents': nri_nonevents, 'IDI': idi}


def bootstrap(part, y, households, function, runs, repeats, seed):
    """runs 是若干组输入（交叉验证每轮一组）；每次抽样对每组算 function 再取平均。"""
    groups = np.unique(households)
    members = [np.flatnonzero(households == group) for group in groups]
    rng = np.random.default_rng(seed)

    def average(ids):
        rows = [function(y[ids], *[column[ids] for column in run]) for run in runs]
        return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    point, draws = average(np.arange(len(y))), []
    for _ in range(repeats):
        ids = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[ids].min() == y[ids].max():
            continue
        draws.append(average(ids))
    return [{'part': part, 'metric': key, 'estimate': point[key],
             'ci95_low': np.quantile([d[key] for d in draws], .025),
             'ci95_high': np.quantile([d[key] for d in draws], .975)} for key in point]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='彩排：打乱真实结局试跑，只检查脚本能不能跑通')
    args = parser.parse_args()
    out = args.out or Path('runs/cls8/extra_rehearsal' if args.rehearsal else 'runs/cls8/extra')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经对过答案了。对答案只做一次，不覆盖旧结果。')
    for done in ['runs/cls8/evaluate', 'runs/cls/evaluate_method1', 'runs/score8/evaluate']:
        assert json.loads((Path(done) / 'summary.json').read_text())['rehearsal'] is False, done

    config = json.loads(Path(CONFIG).read_text())
    seed, repeats = config['seed'], config['bootstrap_repeats']
    grids, cv_repeats = config['target_grids'], CV_REPEATS
    frames, _ = load_data(DATA)
    nlsy8, nlsy16 = fixed_horizon(frames['NLSY79']), frames['NLSY79'].reset_index(drop=True)
    method1_8 = pd.read_csv('runs/cls8/method1/nlsy_predictions.csv')
    method1_16 = pd.read_csv('runs/cls/method1/nlsy_predictions.csv').merge(
        pd.read_csv('runs/cls/evaluate_method1/reference_predictions.csv'), on='pair_id', validate='one_to_one')
    score8 = pd.read_csv('runs/score8/transfer/transfer_predictions.csv.gz')
    assert method1_8.pair_id.tolist() == nlsy8.pair_id.tolist() == score8.pair_id.tolist()
    assert method1_16.pair_id.tolist() == nlsy16.pair_id.tolist()
    nlsy8['S_prob'] = method1_8.S_prob.to_numpy()

    # "只用 S" 在锁住的 224 人上的预测：只用练习部分训练（这一步不看考卷答案）
    dev = nlsy8.loc[nlsy8.analysis_role.eq('development')].reset_index(drop=True)
    dev['y'] = (dev.outcome_cognition27 <= CUTOFF).astype(int)
    test = nlsy8.loc[nlsy8.analysis_role.eq('locked_test')].reset_index(drop=True)
    if args.rehearsal:
        grids = {learner: {name: values[:1] for name, values in grid.items()} for learner, grid in grids.items()}
        cv_repeats, repeats = 1, 50
    locked = pd.read_csv('runs/cls8/method2/locked_predictions.csv')
    assert locked.pair_id.tolist() == test.pair_id.tolist()
    for learner, grid in grids.items():
        prob, label = train_and_predict(dev, test, ['S_prob'], learner, grid, config)
        locked[f'{learner}_S_only_prob'], locked[f'{learner}_S_only_label'] = prob, label
    print('锁住的 224 人："只用 S"的预测算好了', flush=True)

    # 这里开始读 NLSY79 的真实结局
    y8 = (nlsy8.outcome_cognition27 <= CUTOFF).astype(int).to_numpy()
    y16 = (nlsy16.outcome_cognition27 <= CUTOFF).astype(int).to_numpy()
    score_y = nlsy8[TARGET].to_numpy(dtype=float)
    if args.rehearsal:
        rng = np.random.default_rng(0)
        y8, y16, score_y = rng.permutation(y8), rng.permutation(y16), rng.permutation(score_y)
        print('彩排模式：真实结局已被打乱，下面的成绩没有意义，只用来检查脚本\n', flush=True)
    nlsy8['y'] = y8
    h8, h16 = nlsy8.household_id.to_numpy(), nlsy16.household_id.to_numpy()

    # 1. 校准
    calibration_rows = []
    for label, y, households, prob in [('8y_method1_catboost', y8, h8, method1_8.S_prob),
                                       ('8y_reference', y8, h8, method1_8.reference_prob),
                                       ('4_16y_method1_elasticnet', y16, h16, method1_16.S_prob),
                                       ('4_16y_reference', y16, h16, method1_16.reference_prob)]:
        for row in bootstrap('method1_calibration', y, households, calibration, [(prob.to_numpy(),)], repeats, seed):
            calibration_rows.append({'model': label, **row})

    def linear_calibration(y, prediction):
        result = score_metrics(y, prediction)
        return {'calibration_intercept': result['calibration_intercept'],
                'calibration_slope': result['calibration_slope'], 'mean_prediction_error': result['mean_prediction_error']}
    for label, column in [('8y_score_method1_catboost', 'S_score'), ('8y_score_reference', 'simple_prediction')]:
        for row in bootstrap('score_method1_calibration', score_y, h8, linear_calibration,
                             [(score8[column].to_numpy(),)], repeats, seed):
            calibration_rows.append({'model': label, **row})

    # 2. "只用 S"：交叉验证，分法和 cls_evaluate.py 相同
    progress = out / 'progress'
    progress.mkdir(parents=True, exist_ok=True)
    results = []
    for repeat in range(cv_repeats):
        saved = pd.read_csv(f'runs/cls8/evaluate/progress/cv_repeat{repeat}.csv.gz')
        assert saved.pair_id.tolist() == nlsy8.pair_id.tolist()
        path = progress / f'cv_repeat{repeat}.csv.gz'
        if path.exists():
            extra = pd.read_csv(path)
            print(f'第 {repeat + 1} 轮已经跑过，读取存档', flush=True)
        else:
            extra = nlsy8[['pair_id']].copy()
            extra['fold'] = -1
            splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed + repeat)
            for fold, (train_ids, test_ids) in enumerate(splitter.split(nlsy8, nlsy8.y, nlsy8.household_id)):
                train, part = nlsy8.iloc[train_ids].reset_index(drop=True), nlsy8.iloc[test_ids]
                extra.loc[extra.index[test_ids], 'fold'] = fold
                for learner, grid in grids.items():
                    prob, label = train_and_predict(train, part, ['S_prob'], learner, grid, config)
                    extra.loc[extra.index[test_ids], f'{learner}_S_only_prob'] = prob
                    extra.loc[extra.index[test_ids], f'{learner}_S_only_label'] = label
            if not args.rehearsal:  # 彩排时结局被打乱，分法会不同
                assert extra.fold.tolist() == saved.fold.tolist(), 'Folds differ from cls_evaluate.py'
            assert extra.notna().all().all()
            extra.to_csv(path, index=False)
            print(f'第 {repeat + 1} 轮完成', flush=True)
        merged = saved.drop(columns='fold').merge(extra, on='pair_id', validate='one_to_one')
        results.append(merged)

    names = [f'{learner}_{variant}' for learner in grids for variant in ['S_only', 'C', 'A', 'B_prob']]
    comparisons = [(f'{learner}_S_only', f'{learner}_{variant}') for learner in grids for variant in ['A', 'B_prob']]
    models2 = {name: [(r[name + '_prob'].to_numpy(), r[name + '_label'].to_numpy()) for r in results] for name in names}
    rows2, compare2, _ = evaluate('method2_repeated_cv', y8, h8, models2, comparisons, repeats, seed)
    tests = [corrected_t_test(y8, results, first, second) for first, second in comparisons]
    locked = locked.merge(nlsy8[['pair_id', 'y']], on='pair_id', validate='one_to_one')
    models3 = {name: [(locked[name + '_prob'].to_numpy(), locked[name + '_label'].to_numpy())] for name in names}
    rows3, compare3, _ = evaluate('method2_locked_test', locked.y.to_numpy(), locked.household_id.to_numpy(),
                                  models3, comparisons, repeats, seed)

    # 3. B_prob 对 A 的 NRI 和 IDI
    nri_rows = []
    for learner in grids:
        a, b = f'{learner}_A', f'{learner}_B_prob'
        cv_runs = [tuple(r[c].to_numpy() for c in [a + '_prob', a + '_label', b + '_prob', b + '_label']) for r in results]
        locked_run = [tuple(locked[c].to_numpy() for c in [a + '_prob', a + '_label', b + '_prob', b + '_label'])]
        for part, y, households, runs in [('method2_repeated_cv', y8, h8, cv_runs),
                                          ('method2_locked_test', locked.y.to_numpy(), locked.household_id.to_numpy(),
                                           locked_run)]:
            for row in bootstrap(part, y, households, reclassification, runs, repeats, seed):
                nri_rows.append({'comparison': f'{b} vs {a}', **row})

    out.mkdir(parents=True, exist_ok=True)
    tables = {'calibration': pd.DataFrame(calibration_rows), 'S_only_metrics': pd.DataFrame(rows2 + rows3),
              'S_only_comparisons': pd.DataFrame(compare2 + compare3), 'S_only_corrected_t_tests': pd.DataFrame(tests),
              'nri_idi': pd.DataFrame(nri_rows)}
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    locked.drop(columns='y').to_csv(out / 'locked_predictions_S_only.csv', index=False)
    (out / 'summary.json').write_text(json.dumps({
        'rehearsal': args.rehearsal, 'cutoff': CUTOFF, 'horizon_years': HORIZON,
        'calibration': 'logistic recalibration on logit(prediction); in-the-large = intercept with slope fixed at 1',
        'S_only': f'S_prob as the only input; same folds as cls_evaluate.py ({CV_FOLDS}-fold x {cv_repeats}) '
                  'and development/locked_test as cls_method2.py',
        'NRI': 'two-category NRI at the thresholds already chosen inside each training part (max F1)',
        'IDI': 'difference in discrimination slopes', 'bootstrap': 'Household resampling, percentile 95% interval',
        'bootstrap_repeats': repeats, 'seed': seed}, indent=2, ensure_ascii=False))

    pd.set_option('display.width', 200)
    for name, table in tables.items():
        shown = table if 'metric' not in table or name == 'calibration' or name == 'nri_idi' else \
            table.loc[table.metric.eq('AUROC')]
        print(f'\n{name}:')
        print(shown.round(4).to_string(index=False))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
