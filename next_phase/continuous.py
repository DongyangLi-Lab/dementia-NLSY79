"""第 1 点：预测连续认知分数和变化量（动态随访 4-16 年）。

运行（项目根目录）：
    python -m next_phase.continuous --rehearsal     # 彩排：打乱结局，检查能否跑通
    python -m next_phase.continuous                 # 在 NLSY79 开发部分（1,845 人）上评估

内容：
  A. 迁移：HRS 训练 -> NLSY79。两种目标（score / change），三种算法（设置由 HRS 交叉验证定）。
     整体、按随访时长分段、固定 8 年子样本分别报告。
  B. 动态随访 vs 固定 8 年：HRS 用全部 4-16 年配对训练，或只用 8 年配对训练，
     在同一批 NLSY79 8 年样本上比较。
  C. NLSY79 内部：A（自己的变量）对比 A + HRS 预测分 / 预测变化量，重复分组交叉验证。
  D. 供讨论的朴素对照：不变（D = 0）、只用基线分数 + 随访时长。原来的 Reference Model
     （认知 + 年龄）按计划不再纳入。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from . import common as c

PRIMARY_LEARNER = 'catboost'
INTERNAL_FOLDS = 5


def transfer(hrs_train, nlsy, features, grids, config, label):
    """在 hrs_train 上挑设置并训练，给 nlsy 打分。返回 {模型名: 总分预测} 和 HRS 交叉验证记录。"""
    weights = c.person_weights(hrs_train)
    predictions, record = {}, []
    for kind in c.TARGET_KINDS:
        for learner, grid in grids.items():
            params, rmse = c.cv_select(hrs_train, features, learner, grid, config, kind, weights)
            model = c.fit_model(hrs_train, features, learner, params, config, kind, weights)
            name = f'{label}_{kind}_{learner}'
            predictions[name] = c.predict_score(model, nlsy, kind)
            record.append({'model': name, 'params': params, 'hrs_cv_rmse': round(rmse, 4)})
            print(f'  {name}: HRS 交叉验证 RMSE={rmse:.4f} {params}', flush=True)
    return predictions, record


def naive_comparators(hrs, nlsy):
    """朴素对照，只为讨论"预测变化量时还要不要保留 Baseline Model"。"""
    simple = [c.BASELINE, 'followup_years']
    linear = LinearRegression().fit(hrs[simple], c.target_values(hrs, 'score'), sample_weight=c.person_weights(hrs))
    return {'no_change': nlsy[c.BASELINE].to_numpy(dtype=float),
            'baseline_score_only': linear.predict(nlsy[simple])}


def horizon_table(nlsy, dynamic, naive, primary, draws, seed):
    """按随访时长分段（外加固定 8 年子样本）分别算主模型和朴素对照的成绩。"""
    subsets = {band: nlsy.followup_band.eq(band).to_numpy() for band in c.BANDS}
    assert sum(mask.sum() for mask in subsets.values()) == len(nlsy), 'Follow-up band labels do not match the data'
    subsets['exactly_8_survey_years'] = c.eight_year(nlsy)
    shown = {**{n: dynamic[n] for n in primary}, **naive}
    result = {}
    for name, mask in subsets.items():
        if mask.sum() < 30:
            result[name] = {'n': int(mask.sum()), 'note': '人数太少，不报告'}
            continue
        result[name] = c.bootstrap(nlsy.loc[mask].reset_index(drop=True), {n: p[mask] for n, p in shown.items()},
                                   [(ref, new) for ref in naive for new in primary], draws, seed)
    return result


def internal_fold(nlsy, sets, config, grids, repeat, fold, train_ids, test_ids):
    """NLSY79 内部的一折：变量筛选和设置都只用训练部分。"""
    config = dict(config, threads=1)
    train, test = nlsy.iloc[train_ids].reset_index(drop=True), nlsy.iloc[test_ids]
    assert not set(train.household_id) & set(test.household_id), 'Household leakage'
    base = (c.drop_high_missing(train, list(sets['common_primary29']))
            + c.drop_high_missing(train, list(sets['nlsy_additional82'])))
    variants = {'A': base, 'A_plus_S_score': base + ['S_score'], 'A_plus_S_change': base + ['S_change']}
    out = {}
    for kind in c.TARGET_KINDS:
        for learner, grid in grids.items():
            for variant, features in variants.items():
                params, _ = c.cv_select(train, features, learner, grid, config, kind)
                model = c.fit_model(train, features, learner, params, config, kind)
                out[f'{variant}_{kind}_{learner}'] = c.predict_score(model, test, kind)
    print(f'  内部第 {repeat + 1} 轮第 {fold + 1} 折完成', flush=True)
    return repeat, test_ids, out


def internal_cv(nlsy, sets, config, grids, repeats, jobs):
    """重复分组交叉验证。返回 {模型名: [每一轮的预测]}。"""
    tasks = []
    for repeat in range(repeats):
        order = np.random.default_rng(config['seed'] + repeat).permutation(len(nlsy))
        splitter = GroupKFold(n_splits=INTERNAL_FOLDS)
        for fold, (a, b) in enumerate(splitter.split(order, groups=nlsy.household_id.to_numpy()[order])):
            tasks.append((repeat, fold, np.sort(order[a]), np.sort(order[b])))
    done = Parallel(n_jobs=jobs)(delayed(internal_fold)(nlsy, sets, config, grids, *task) for task in tasks)
    runs = {name: [np.full(len(nlsy), np.nan) for _ in range(repeats)] for name in done[0][2]}
    for repeat, test_ids, out in done:
        for name, values in out.items():
            runs[name][repeat][test_ids] = values
    assert all(np.isfinite(r).all() for values in runs.values() for r in values), 'Incomplete predictions'
    return runs


def internal_summary(nlsy, runs, repeats, seed):
    """每个模型先按轮算成绩再平均；差值的区间用按家庭 bootstrap（各轮用同一批抽样）。"""
    y = nlsy[c.TARGET].to_numpy(dtype=float)
    baseline = nlsy[c.BASELINE].to_numpy(dtype=float)
    households = nlsy.household_id.to_numpy()
    groups = np.unique(households)
    members = [np.flatnonzero(households == g) for g in groups]
    keys = ['RMSE', 'MAE', 'R2_score', 'R2_change']

    def average(name, ids):
        rows = [c.metrics(y[ids], baseline[ids], r[ids]) for r in runs[name]]
        return {k: float(np.mean([row[k] for row in rows])) for k in keys}

    every = np.arange(len(y))
    models = [{'model': name, 'n': len(y),
               **{k: {'estimate': round(v, 4)} for k, v in average(name, every).items()}} for name in runs]
    pairs = [(name.replace('A_plus_S_score', 'A').replace('A_plus_S_change', 'A'), name)
             for name in runs if name.startswith('A_plus')]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(repeats)]
    cache = {name: [average(name, ids) for ids in draws] for name in runs}
    comparisons = []
    for ref, new in pairs:
        row = {'comparison': f'{new} - {ref}'}
        for k in keys:
            values = [b[k] - a[k] for a, b in zip(cache[ref], cache[new])]
            row[k] = {'difference': round(average(new, every)[k] - average(ref, every)[k], 4),
                      'ci95': [round(float(np.quantile(values, q)), 4) for q in [.025, .975]]}
        comparisons.append(row)
    return {'models': models, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='打乱结局、缩小计算量，只检查能否跑通')
    parser.add_argument('--final', action='store_true', help='在锁定测试集上评估（定稿后只用一次）')
    parser.add_argument('--repeats', type=int, default=10, help='NLSY79 内部交叉验证轮数')
    parser.add_argument('--bootstrap', type=int, default=None)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    out = args.out or c.ROOT / 'runs/next_phase' / (
        'continuous_rehearsal' if args.rehearsal else 'continuous_final' if args.final else 'continuous')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经有结果；换一个 --out，旧结果不覆盖。')

    hrs, nlsy, sets, config = c.load(args.final)
    features = list(sets['common_primary29'])
    grids, target_grids = config['endpoint_grids'], config['target_grids']
    repeats, draws = args.repeats, args.bootstrap or config['bootstrap_repeats']
    if args.rehearsal:
        nlsy = c.shuffle_outcomes(nlsy)
        hrs = hrs.loc[hrs.household_id.isin(sorted(hrs.household_id.unique())[::10])].reset_index(drop=True)
        grids = {k: {p: v[:1] for p, v in g.items()} for k, g in grids.items()}
        target_grids = {k: {p: v[:1] for p, v in g.items()} for k, g in target_grids.items()}
        repeats, draws = 1, 50
        print('彩排模式：结局已打乱，成绩没有意义\n', flush=True)
    seed = config['seed']

    print(f'A. 动态随访迁移：HRS {len(hrs)} 对 -> NLSY79 {len(nlsy)} 人', flush=True)
    dynamic, record = transfer(hrs, nlsy, features, grids, config, 'dynamic')
    naive = naive_comparators(hrs, nlsy)
    primary = [f'dynamic_{kind}_{PRIMARY_LEARNER}' for kind in c.TARGET_KINDS]
    overall = c.bootstrap(nlsy, dynamic, [(primary[0], primary[1])], draws, seed)
    naive_eval = c.bootstrap(nlsy, {**naive, **{n: dynamic[n] for n in primary}},
                             [(ref, new) for ref in naive for new in primary], draws, seed)

    horizons = horizon_table(nlsy, dynamic, naive, primary, draws, seed)

    print('\nB. 只用 8 年配对训练 HRS，和动态版本在同一批 NLSY79 8 年样本上比较', flush=True)
    mask = c.eight_year(nlsy)
    hrs8, nlsy8 = hrs.loc[c.eight_year(hrs)].reset_index(drop=True), nlsy.loc[mask].reset_index(drop=True)
    fixed, record8 = transfer(hrs8, nlsy8, features, grids, config, 'fixed8')
    both = {**fixed, **{n: p[mask] for n, p in dynamic.items()}}
    horizon_training = c.bootstrap(nlsy8, both, [(n, n.replace('fixed8', 'dynamic')) for n in fixed], draws, seed)

    print('\nC. NLSY79 内部：加入 HRS 预测分 / 预测变化量', flush=True)
    nlsy_s = nlsy.copy()
    nlsy_s['S_score'] = dynamic[f'dynamic_score_{PRIMARY_LEARNER}']
    nlsy_s['S_change'] = dynamic[f'dynamic_change_{PRIMARY_LEARNER}'] - nlsy[c.BASELINE]
    runs = internal_cv(nlsy_s, sets, config, target_grids, repeats, args.jobs)
    internal = internal_summary(nlsy_s, runs, min(draws, 500), seed)

    out.mkdir(parents=True, exist_ok=True)
    # 逐人预测只留在 runs/（被 git 忽略）
    ids = nlsy[['pair_id', 'person_id', 'household_id', 'followup_years']]
    pd.concat([ids, pd.DataFrame({**dynamic, **naive})], axis=1).to_csv(out / 'transfer_predictions.csv.gz', index=False)
    c.write_json(out / 'summary.json', {
        'rehearsal': args.rehearsal, 'evaluated_on': 'locked_test' if args.final else 'development',
        'n_hrs_pairs': len(hrs), 'n_hrs_people': int(hrs.person_id.nunique()), 'n_nlsy': len(nlsy),
        'n_hrs_pairs_8y': len(hrs8), 'n_nlsy_8y': len(nlsy8), 'seed': seed, 'bootstrap_repeats': draws,
        'internal_cv': {'folds': INTERNAL_FOLDS, 'repeats': repeats},
        'hrs_cv': record + record8, 'transfer_overall': overall, 'naive_comparators': naive_eval,
        'transfer_by_horizon': horizons, 'dynamic_vs_fixed8': horizon_training, 'nlsy_internal': internal})

    print('\n迁移到 NLSY79（全部随访时长）：')
    print(c.table(overall['models'], ['RMSE', 'MAE', 'R2_score', 'R2_change', 'r_change']))
    print('\n朴素对照 vs 主模型：')
    print(c.table(naive_eval['models'], ['RMSE', 'MAE', 'R2_score', 'R2_change', 'r_change']))
    print('\nNLSY79 内部交叉验证：')
    print(c.table(internal['models'], ['RMSE', 'MAE', 'R2_score', 'R2_change']))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
