"""对答案（是/否版本，8 年）：这是唯一会看 NLSY79 真实结局的脚本。

运行方法（在 part2 环境里，先跑完 cls_method1.py 和 cls_method2.py）：
    python cls_evaluate.py --rehearsal   # 彩排：把真实结局打乱后试跑，只检查脚本能不能跑通，不算对答案
    python cls_evaluate.py               # 正式对答案。只跑一次，跑完后不再改设置重跑

一共三部分，设置都在运行前定好：
  1. 方法一：HRS 训练的模型在全部 NLSY79（1,117 人）上的成绩，并和对照机器（基线认知 + 年龄）比较。
  2. 方法二，主要结果：在全部 NLSY79 上做重复交叉验证（5 份 x 10 轮），比较 A 和 B。
  3. 方法二，补充结果：cls_method2.py 用练习部分训练好的模型，在锁住的 224 人上的成绩。
主要比较：CatBoost 的 B_prob 对 A（CatBoost 是东阳配置里的 primary_target_learner；B_prob 是学姐 12 月 3 日邮件里的模型 B）。

成绩：AUROC、AUPRC、Brier（越小越好）、Accuracy、F1。
误差范围：按家庭有放回地抽样（和东阳 evaluation.py 的做法一样），次数读东阳配置的 bootstrap_repeats，取 2.5% 和 97.5% 分位数。
          两个模型比较时，每次抽样用同一批人，算"差值"的范围。

第 2 部分每一轮的做法（照 cls_method2.py，只是把"练习部分"换成这一轮的 4 份）：
  - 5 份按家庭分组、按是否受损分层（同一家人在同一份里；每份受损比例接近）
  - 缺失太多的变量、试用设置、阈值，都只用这一轮的 4 份来定；里面挑设置时用东阳的 cv_fold5
  - A 和 B 每一轮用完全相同的分法
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import cls_method2
from cls_method1 import (CONFIG, CUTOFF, DATA, HORIZON, MAX_MISSING, FittedClassifier, best_f1_threshold,
                         drop_high_missing, fixed_horizon, settings)
from part2_models.data import load_data

CV_FOLDS, CV_REPEATS = 5, 10          # 学姐计划文档：重复 5 折交叉验证 10 轮
PRIMARY_VARIANT = 'B_prob'            # 学姐 12 月 3 日邮件：模型 B = 模型 A + HRS 预测的受损概率
METRICS = ['AUROC', 'AUPRC', 'Brier', 'Accuracy', 'F1']


def scores(y, prob, label):
    """一组预测的 5 个成绩。prob 是受损概率，label 是按阈值判的是/否。"""
    hit = float(np.sum((label == 1) & (y == 1)))
    predicted, actual = float(np.sum(label == 1)), float(np.sum(y == 1))
    return {'AUROC': roc_auc_score(y, prob), 'AUPRC': average_precision_score(y, prob),
            'Brier': float(np.mean((prob - y) ** 2)), 'Accuracy': float(np.mean(label == y)),
            'F1': 2 * hit / (predicted + actual) if predicted + actual else 0.0}


def average_scores(y, runs, ids=None):
    """runs 是同一个模型的若干组 (概率, 是/否)（交叉验证每轮一组，其他情况只有一组），返回各组成绩的平均。"""
    rows = [scores(y if ids is None else y[ids], prob if ids is None else prob[ids],
                   label if ids is None else label[ids]) for prob, label in runs]
    return {name: float(np.mean([row[name] for row in rows])) for name in METRICS}


def evaluate(part, y, households, models, comparisons, repeats, seed):
    """算每个模型的成绩和误差范围，以及每组比较（后者减前者）的差值和误差范围。"""
    y, households = np.asarray(y, dtype=int), np.asarray(households)
    groups = np.unique(households)
    members = [np.flatnonzero(households == group) for group in groups]
    rng = np.random.default_rng(seed)
    point = {name: average_scores(y, runs) for name, runs in models.items()}
    draws = {name: [] for name in models}
    for _ in range(repeats):
        ids = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[ids].min() == y[ids].max():
            continue  # 抽到的人全是同一类时算不了 AUROC，跳过这一次
        for name, runs in models.items():
            draws[name].append(average_scores(y, runs, ids))
    used = len(next(iter(draws.values())))
    model_rows, comparison_rows = [], []
    for name in models:
        for metric in METRICS:
            values = [draw[metric] for draw in draws[name]]
            model_rows.append({'part': part, 'model': name, 'metric': metric, 'estimate': point[name][metric],
                               'ci95_low': np.quantile(values, .025), 'ci95_high': np.quantile(values, .975)})
    for first, second in comparisons:
        for metric in METRICS:
            values = [b[metric] - a[metric] for a, b in zip(draws[first], draws[second])]
            comparison_rows.append({'part': part, 'comparison': f'{second} - {first}', 'metric': metric,
                                    'difference': point[second][metric] - point[first][metric],
                                    'ci95_low': np.quantile(values, .025), 'ci95_high': np.quantile(values, .975)})
    info = {'people': len(y), 'impaired': int(y.sum()), 'households': len(groups),
            'bootstrap_repeats': repeats, 'bootstrap_used': used}
    return model_rows, comparison_rows, info


def train_and_predict(train, test, features, learner, grid, config):
    """照 cls_method2.py：在 train 里交叉验证挑设置、定阈值，用全部 train 重新训练，再给 test 算概率。"""
    best = None
    for params in settings(grid):
        prob = cls_method2.cross_validate(train, features, learner, params, config)
        auroc = roc_auc_score(train.y, prob)
        if best is None or auroc > best['AUROC']:
            best = {'params': params, 'AUROC': auroc, 'prob': prob}
    threshold = best_f1_threshold(train.y, best['prob'], None)
    model = FittedClassifier(learner, features, best['params'], config['seed'], config['threads'])
    model.fit(train, train.y)
    prob = model.predict_proba(test)
    return prob, (prob >= threshold).astype(int)


def repeated_cv(nlsy, sets, grids, config, repeats, progress):
    """方法二的重复交叉验证。每一轮的预测存进 progress，中途断了可以接着跑。返回每一轮每个人的预测。"""
    progress.mkdir(parents=True, exist_ok=True)
    results = []
    for repeat in range(repeats):
        path = progress / f'cv_repeat{repeat}.csv.gz'
        if path.exists():
            saved = pd.read_csv(path)
            assert saved.pair_id.tolist() == nlsy.pair_id.tolist(), 'Saved progress does not match the data'
            results.append(saved)
            print(f'第 {repeat + 1} 轮已经跑过，读取存档', flush=True)
            continue
        out = nlsy[['pair_id']].copy()
        out['fold'] = -1
        splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=config['seed'] + repeat)
        for fold, (train_ids, test_ids) in enumerate(splitter.split(nlsy, nlsy.y, nlsy.household_id)):
            train, test = nlsy.iloc[train_ids].reset_index(drop=True), nlsy.iloc[test_ids]
            assert not set(train.household_id) & set(test.household_id), 'Household leakage'
            out.loc[out.index[test_ids], 'fold'] = fold
            common, _ = drop_high_missing(train, list(sets['common_primary29']))
            additional, _ = drop_high_missing(train, list(sets['nlsy_additional82']))
            variants = {'C': common, 'A': common + additional, 'B_prob': common + additional + ['S_prob'],
                        'B_score': common + additional + ['S_score'], 'B_change': common + additional + ['S_delta']}
            for learner, grid in grids.items():
                for variant, features in variants.items():
                    prob, label = train_and_predict(train, test, features, learner, grid, config)
                    out.loc[out.index[test_ids], f'{learner}_{variant}_prob'] = prob
                    out.loc[out.index[test_ids], f'{learner}_{variant}_label'] = label
            print(f'第 {repeat + 1} 轮第 {fold + 1} 份完成', flush=True)
        assert out.notna().all().all() and out.fold.ge(0).all(), 'Incomplete cross-validation predictions'
        pending = path.with_name('pending_' + path.name)
        out.to_csv(pending, index=False)
        pending.rename(path)
        results.append(out)
    return results


def corrected_t_test(y, results, first, second):
    """校正的重复抽样 t 检验（Nadeau-Bengio）：用每一轮每一份的 AUROC 差值，校正各份训练数据重叠的问题。"""
    differences = []
    for out in results:
        for fold in sorted(out.fold.unique()):
            ids = np.flatnonzero(out.fold.eq(fold).to_numpy())
            differences.append(roc_auc_score(y[ids], out[second + '_prob'].to_numpy()[ids])
                               - roc_auc_score(y[ids], out[first + '_prob'].to_numpy()[ids]))
    differences = np.asarray(differences)
    variance = differences.var(ddof=1)
    if variance == 0:
        return {'comparison': f'{second} - {first}', 'folds': len(differences), 'mean_fold_difference': 0.0,
                't': None, 'p_value': None}
    # 每一份是 1/5 的人当考卷、4/5 的人练习，所以 考卷人数 / 练习人数 = 1 / (份数 - 1)
    t = differences.mean() / np.sqrt((1 / len(differences) + 1 / (CV_FOLDS - 1)) * variance)
    return {'comparison': f'{second} - {first}', 'folds': len(differences),
            'mean_fold_difference': float(differences.mean()), 't': float(t),
            'p_value': float(2 * stats.t.sf(abs(t), len(differences) - 1))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method1', type=Path, default=Path('runs/cls8/method1'))
    parser.add_argument('--method2', type=Path, default=Path('runs/cls8/method2'))
    parser.add_argument('--transfer', type=Path, default=Path('runs/main/transfer'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='彩排：打乱真实结局试跑，只检查脚本能不能跑通')
    args = parser.parse_args()
    out = args.out or Path('runs/cls8/evaluate_rehearsal' if args.rehearsal else 'runs/cls8/evaluate')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经对过答案了。对答案只做一次，不覆盖旧结果。')

    config = json.loads(Path(CONFIG).read_text())
    frames, spec = load_data(DATA)
    sets = spec['features']['feature_sets']
    nlsy = fixed_horizon(frames['NLSY79'])
    method1 = pd.read_csv(args.method1 / 'nlsy_predictions.csv')
    assert method1.pair_id.tolist() == nlsy.pair_id.tolist(), 'Method 1 predictions do not match the data'
    transfer = pd.read_csv(args.transfer / 'transfer_predictions.csv.gz')[['pair_id', 'S_score', 'S_delta']]
    nlsy = nlsy.merge(method1[['pair_id', 'S_prob']], on='pair_id', validate='one_to_one')
    nlsy = nlsy.merge(transfer, on='pair_id', validate='one_to_one')
    assert len(nlsy) == len(method1) and nlsy[['S_prob', 'S_score', 'S_delta']].notna().all().all()
    selection2 = json.loads((args.method2 / 'selection.json').read_text())
    assert selection2['horizon_years'] == HORIZON and not selection2['test_outcomes_used']

    # 这里第一次读 NLSY79 的真实结局
    nlsy['y'] = (nlsy.outcome_cognition27 <= CUTOFF).astype(int)
    grids, cv_repeats, bootstrap_repeats = config['target_grids'], CV_REPEATS, config['bootstrap_repeats']
    if args.rehearsal:
        # 彩排：把结局随机打乱（成绩没有意义），并把计算量减到最小
        nlsy['y'] = np.random.default_rng(0).permutation(nlsy.y.to_numpy())
        grids = {learner: {name: values[:1] for name, values in grid.items()} for learner, grid in grids.items()}
        cv_repeats, bootstrap_repeats = 1, 50
        print('彩排模式：真实结局已被打乱，下面的成绩没有意义，只用来检查脚本\n', flush=True)
    y, households, seed = nlsy.y.to_numpy(), nlsy.household_id.to_numpy(), config['seed']
    primary_learner = config['primary_target_learner']
    names = [f'{learner}_{variant}' for learner in grids for variant in ['C', 'A', 'B_prob', 'B_score', 'B_change']]
    comparisons = [(f'{learner}_A', f'{learner}_{variant}') for learner in grids
                   for variant in ['B_prob', 'B_score', 'B_change']]
    primary = f'{primary_learner}_{PRIMARY_VARIANT} - {primary_learner}_A'

    # 先把最花时间的交叉验证跑完（中途可以断点续跑），再一次算出三部分的成绩
    results = repeated_cv(nlsy, sets, grids, config, cv_repeats, out / 'progress')

    # 第 1 部分：方法一
    models1 = {'method1': [(method1.S_prob.to_numpy(), method1.predicted_impaired.to_numpy())],
               'reference': [(method1.reference_prob.to_numpy(), method1.reference_impaired.to_numpy())]}
    rows1, compare1, info1 = evaluate('method1_all_nlsy', y, households, models1, [('reference', 'method1')],
                                      bootstrap_repeats, seed)

    # 第 2 部分：方法二，重复交叉验证（主要结果）
    models2 = {name: [(r[name + '_prob'].to_numpy(), r[name + '_label'].to_numpy()) for r in results] for name in names}
    rows2, compare2, info2 = evaluate('method2_repeated_cv', y, households, models2, comparisons,
                                      bootstrap_repeats, seed)
    tests = [corrected_t_test(y, results, first, second) for first, second in comparisons]

    # 第 3 部分：方法二，锁住的人（补充结果）。预测是 cls_method2.py 早就存好的，这里只对答案
    locked = pd.read_csv(args.method2 / 'locked_predictions.csv')
    locked = locked.merge(nlsy[['pair_id', 'y']], on='pair_id', validate='one_to_one')
    assert len(locked) == int(nlsy.analysis_role.eq('locked_test').sum()), 'Locked predictions do not match the data'
    models3 = {name: [(locked[name + '_prob'].to_numpy(), locked[name + '_label'].to_numpy())] for name in names}
    rows3, compare3, info3 = evaluate('method2_locked_test', locked.y.to_numpy(), locked.household_id.to_numpy(),
                                      models3, comparisons, bootstrap_repeats, seed)

    model_table = pd.DataFrame(rows1 + rows2 + rows3)
    comparison_table = pd.DataFrame(compare1 + compare2 + compare3)
    comparison_table['primary'] = (comparison_table.part.eq('method2_repeated_cv')
                                   & comparison_table.comparison.eq(primary) & comparison_table.metric.eq('AUROC'))
    model_table.to_csv(out / 'model_metrics.csv', index=False)
    comparison_table.to_csv(out / 'comparisons.csv', index=False)
    pd.DataFrame(tests).to_csv(out / 'cv_corrected_t_tests.csv', index=False)
    selection1 = json.loads((args.method1 / 'selection.json').read_text())
    (out / 'summary.json').write_text(json.dumps({
        'rehearsal': args.rehearsal, 'cutoff': CUTOFF, 'horizon_years': HORIZON, 'max_missing': MAX_MISSING,
        'method1': {'winner': selection1['winner'], 'tabicl_included': selection1['tabicl_included'], **info1},
        'method2_main': {'design': f'{CV_FOLDS}-fold household-grouped stratified cross-validation, {cv_repeats} repeats, '
                                   'all NLSY79 people; variables, settings and thresholds chosen inside each training part',
                         'primary_comparison': primary, 'primary_metric': 'AUROC', **info2},
        'method2_supplement': {'design': 'development-trained models from cls_method2.py scored on locked_test', **info3},
        'bootstrap': 'Paired household resampling, percentile 95% interval', 'seed': seed}, indent=2, ensure_ascii=False))

    pd.set_option('display.width', 200)
    print('\n各模型的 AUROC：')
    print(model_table.loc[model_table.metric.eq('AUROC')].round(4).to_string(index=False))
    print('\n比较（后者减前者）的 AUROC 差值：')
    print(comparison_table.loc[comparison_table.metric.eq('AUROC')].round(4).to_string(index=False))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
