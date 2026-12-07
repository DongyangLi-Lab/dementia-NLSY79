"""对答案（分数版本，8 年）：分数版本里唯一会看 NLSY79 真实分数的脚本。

运行方法（在 part2 环境里，先跑完 score8_method1.py 和 score8_method2.py）：
    python score8_evaluate.py --rehearsal   # 彩排：把真实分数打乱后试跑，只检查脚本能不能跑通，不算对答案
    python score8_evaluate.py               # 正式对答案。只跑一次，跑完后不再改设置重跑

照抄是/否版本 cls_evaluate.py 的三部分（那套做法东阳同意过），只把成绩换成预测分数用的指标：
  1. 方法一：HRS 训练的冠军给的分数（S_score）在全部 NLSY79（1,117 人）上的成绩，并和对照机器比较
     （东阳的 simple 模型：基线认知 + 年龄 + 间隔年数）。另列"分数不变"和变化量模型的成绩作参考。
  2. 方法二，主要结果：在全部 NLSY79 上做重复交叉验证（5 份 x 10 轮），比较 A 和 B_score、B_change。
  3. 方法二，补充结果：score8_method2.py 用练习部分训练好的模型，在锁住的 224 人上的成绩。
主要比较：CatBoost 的 B_change 对 A，看 RMSE（东阳 planning/experiment_config.json 里的
primary_target_learner 和 primary_increment）。

成绩：RMSE（平均差几分，越小越好）、MAE（平均绝对误差，越小越好）、R2（越大越好）。
误差范围：按家庭有放回地抽样，次数读东阳配置的 bootstrap_repeats，取 2.5% 和 97.5% 分位数。
          两个模型比较时，每次抽样用同一批人，算"差值"（后者减前者）的范围。RMSE 差值为负 = 后者更准。

第 2 部分每一轮的做法（照 score8_method2.py，只是把"练习部分"换成这一轮的 4 份）：
  - 5 份按家庭分组、按是否受损（<=11 分）分层，分法和 cls_evaluate.py 完全相同
  - 缺失太多的变量、试用设置，都只用这一轮的 4 份来定；挑设置直接用东阳的 workflow.search（cv_fold5，看 RMSE）
  - A 和 B 每一轮用完全相同的分法
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold

from cls_evaluate import CV_FOLDS, CV_REPEATS
from cls_method1 import CONFIG, CUTOFF, DATA, HORIZON, MAX_MISSING, drop_high_missing, fixed_horizon
from part2_models.data import TARGET, load_data
from part2_models.estimators import FittedRegressor
from part2_models.store import verify_stage
from part2_models.workflow import search

PRIMARY_VARIANT = 'B_change'          # 东阳配置的 primary_increment
VARIANTS = ['C', 'A', 'B_score', 'B_change']
METRICS = ['RMSE', 'MAE', 'R2']


def scores(y, prediction):
    error = prediction - y
    mse = float(np.mean(error ** 2))
    return {'RMSE': np.sqrt(mse), 'MAE': float(np.mean(np.abs(error))), 'R2': 1 - mse / float(np.var(y))}


def average_scores(y, runs, ids=None):
    """runs 是同一个模型的若干组预测（交叉验证每轮一组，其他情况只有一组），返回各组成绩的平均。"""
    rows = [scores(y if ids is None else y[ids], prediction if ids is None else prediction[ids]) for prediction in runs]
    return {name: float(np.mean([row[name] for row in rows])) for name in METRICS}


def evaluate(part, y, households, models, comparisons, repeats, seed):
    """算每个模型的成绩和误差范围，以及每组比较（后者减前者）的差值和误差范围。"""
    y, households = np.asarray(y, dtype=float), np.asarray(households)
    groups = np.unique(households)
    members = [np.flatnonzero(households == group) for group in groups]
    rng = np.random.default_rng(seed)
    point = {name: average_scores(y, runs) for name, runs in models.items()}
    draws = {name: [] for name in models}
    for _ in range(repeats):
        ids = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
        for name, runs in models.items():
            draws[name].append(average_scores(y, runs, ids))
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
    info = {'people': len(y), 'households': len(groups), 'bootstrap_repeats': repeats}
    return model_rows, comparison_rows, info


def train_and_predict(train, test, features, learner, grid, config):
    """照 score8_method2.py：在 train 里用东阳的 search 挑设置（看 RMSE），用全部 train 重新训练，再给 test 打分。"""
    params, _, _ = search(train, features, learner, grid, config, False)
    model = FittedRegressor(learner, features, params, config['seed'], config['threads'])
    model.fit(train, train[TARGET])
    return model.predict(test)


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
        impaired = (nlsy[TARGET] <= CUTOFF).astype(int)
        splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=config['seed'] + repeat)
        for fold, (train_ids, test_ids) in enumerate(splitter.split(nlsy, impaired, nlsy.household_id)):
            train, test = nlsy.iloc[train_ids].reset_index(drop=True), nlsy.iloc[test_ids]
            assert not set(train.household_id) & set(test.household_id), 'Household leakage'
            out.loc[out.index[test_ids], 'fold'] = fold
            common, _ = drop_high_missing(train, list(sets['common_primary29']))
            additional, _ = drop_high_missing(train, list(sets['nlsy_additional82']))
            variants = {'C': common, 'A': common + additional, 'B_score': common + additional + ['S_score'],
                        'B_change': common + additional + ['S_delta']}
            for learner, grid in grids.items():
                for variant, features in variants.items():
                    out.loc[out.index[test_ids], f'{learner}_{variant}'] = train_and_predict(
                        train, test, features, learner, grid, config)
            print(f'第 {repeat + 1} 轮第 {fold + 1} 份完成', flush=True)
        assert out.notna().all().all() and out.fold.ge(0).all(), 'Incomplete cross-validation predictions'
        pending = path.with_name('pending_' + path.name)
        out.to_csv(pending, index=False)
        pending.rename(path)
        results.append(out)
    return results


def corrected_t_test(y, results, first, second):
    """校正的重复抽样 t 检验（Nadeau-Bengio）：用每一轮每一份的 RMSE 差值（后者减前者），校正各份训练数据重叠的问题。"""
    differences = []
    for out in results:
        for fold in sorted(out.fold.unique()):
            ids = np.flatnonzero(out.fold.eq(fold).to_numpy())
            differences.append(scores(y[ids], out[second].to_numpy()[ids])['RMSE']
                               - scores(y[ids], out[first].to_numpy()[ids])['RMSE'])
    differences = np.asarray(differences)
    variance = differences.var(ddof=1)
    if variance == 0:
        return {'comparison': f'{second} - {first}', 'metric': 'RMSE', 'folds': len(differences),
                'mean_fold_difference': 0.0, 't': None, 'p_value': None}
    t = differences.mean() / np.sqrt((1 / len(differences) + 1 / (CV_FOLDS - 1)) * variance)
    return {'comparison': f'{second} - {first}', 'metric': 'RMSE', 'folds': len(differences),
            'mean_fold_difference': float(differences.mean()), 't': float(t),
            'p_value': float(2 * stats.t.sf(abs(t), len(differences) - 1))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=Path('runs/score8'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='彩排：打乱真实分数试跑，只检查脚本能不能跑通')
    args = parser.parse_args()
    out = args.out or args.runs / ('evaluate_rehearsal' if args.rehearsal else 'evaluate')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经对过答案了。对答案只做一次，不覆盖旧结果。')

    config = json.loads(Path(CONFIG).read_text())
    for stage in ['source', 'transfer', 'target']:
        verify_stage(args.runs / stage)
    selection1 = json.loads((args.runs / 'source/selection.json').read_text())
    selection2 = json.loads((args.runs / 'target/selection.json').read_text())
    assert selection2['horizon_years'] == HORIZON and not selection2['test_outcomes_used']
    frames, spec = load_data(DATA)
    sets = spec['features']['feature_sets']
    nlsy = fixed_horizon(frames['NLSY79'])
    transfer = pd.read_csv(args.runs / 'transfer/transfer_predictions.csv.gz')
    assert transfer.pair_id.tolist() == nlsy.pair_id.tolist(), 'Transfer predictions do not match the data'
    nlsy = nlsy.merge(transfer[['pair_id', 'S_score', 'S_delta']], on='pair_id', validate='one_to_one')

    # 这里第一次读 NLSY79 的真实分数
    grids, cv_repeats, bootstrap_repeats = config['target_grids'], CV_REPEATS, config['bootstrap_repeats']
    if args.rehearsal:
        # 彩排：把真实分数随机打乱（成绩没有意义），并把计算量减到最小
        nlsy[TARGET] = np.random.default_rng(0).permutation(nlsy[TARGET].to_numpy())
        grids = {learner: {name: values[:1] for name, values in grid.items()} for learner, grid in grids.items()}
        cv_repeats, bootstrap_repeats = 1, 50
        print('彩排模式：真实分数已被打乱，下面的成绩没有意义，只用来检查脚本\n', flush=True)
    y, households, seed = nlsy[TARGET].to_numpy(dtype=float), nlsy.household_id.to_numpy(), config['seed']
    primary_learner = config['primary_target_learner']
    assert config['primary_increment'] == PRIMARY_VARIANT
    names = [f'{learner}_{variant}' for learner in grids for variant in VARIANTS]
    comparisons = [(f'{learner}_A', f'{learner}_{variant}') for learner in grids for variant in ['B_score', 'B_change']]
    primary = f'{primary_learner}_{PRIMARY_VARIANT} - {primary_learner}_A'

    # 先把最花时间的交叉验证跑完（中途可以断点续跑），再一次算出三部分的成绩
    results = repeated_cv(nlsy, sets, grids, config, cv_repeats, out / 'progress')

    # 第 1 部分：方法一
    models1 = {'method1': [transfer.S_score.to_numpy()], 'reference': [transfer.simple_prediction.to_numpy()],
               'trajectory': [transfer.trajectory_endpoint.to_numpy()],
               'persistence': [transfer.persistence_prediction.to_numpy()]}
    rows1, compare1, info1 = evaluate('method1_all_nlsy', y, households, models1,
                                      [('reference', 'method1'), ('persistence', 'method1')], bootstrap_repeats, seed)

    # 第 2 部分：方法二，重复交叉验证（主要结果）
    models2 = {name: [r[name].to_numpy() for r in results] for name in names}
    rows2, compare2, info2 = evaluate('method2_repeated_cv', y, households, models2, comparisons,
                                      bootstrap_repeats, seed)
    tests = [corrected_t_test(y, results, first, second) for first, second in comparisons]

    # 第 3 部分：方法二，锁住的人（补充结果）。预测是 score8_method2.py 早就存好的，这里只对答案
    locked = pd.read_csv(args.runs / 'target/locked_predictions.csv.gz')
    locked = locked.merge(nlsy[['pair_id', TARGET]], on='pair_id', validate='one_to_one')
    assert len(locked) == int(nlsy.analysis_role.eq('locked_test').sum()), 'Locked predictions do not match the data'
    models3 = {name: [locked[name].to_numpy()] for name in names}
    rows3, compare3, info3 = evaluate('method2_locked_test', locked[TARGET].to_numpy(), locked.household_id.to_numpy(),
                                      models3, comparisons, bootstrap_repeats, seed)

    model_table = pd.DataFrame(rows1 + rows2 + rows3)
    comparison_table = pd.DataFrame(compare1 + compare2 + compare3)
    comparison_table['primary'] = (comparison_table.part.eq('method2_repeated_cv')
                                   & comparison_table.comparison.eq(primary) & comparison_table.metric.eq('RMSE'))
    model_table.to_csv(out / 'model_metrics.csv', index=False)
    comparison_table.to_csv(out / 'comparisons.csv', index=False)
    pd.DataFrame(tests).to_csv(out / 'cv_corrected_t_tests.csv', index=False)
    (out / 'summary.json').write_text(json.dumps({
        'rehearsal': args.rehearsal, 'outcome': TARGET, 'horizon_years': HORIZON, 'max_missing': MAX_MISSING,
        'method1': {'winner': selection1['endpoint_winner'], 'reference': 'simple (baseline cognition, age, follow-up years)',
                    **info1},
        'method2_main': {'design': f'{CV_FOLDS}-fold household-grouped cross-validation stratified by impairment, '
                                   f'{cv_repeats} repeats, all NLSY79 people; variables and settings chosen inside '
                                   'each training part', 'primary_comparison': primary, 'primary_metric': 'RMSE', **info2},
        'method2_supplement': {'design': 'development-trained models from score8_method2.py scored on locked_test', **info3},
        'bootstrap': 'Paired household resampling, percentile 95% interval', 'seed': seed}, indent=2, ensure_ascii=False))

    pd.set_option('display.width', 200)
    print('\n各模型的 RMSE（越小越好）：')
    print(model_table.loc[model_table.metric.eq('RMSE')].round(4).to_string(index=False))
    print('\n比较（后者减前者）的 RMSE 差值（负数 = 后者更准）：')
    print(comparison_table.loc[comparison_table.metric.eq('RMSE')].round(4).to_string(index=False))
    print('\n校正 t 检验：')
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
