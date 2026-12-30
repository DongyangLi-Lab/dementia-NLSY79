"""第 4 点：样本重加权与领域自适应，改善 HRS -> NLSY79 的迁移。

运行（项目根目录）：
    python -m next_phase.adaptation --rehearsal
    python -m next_phase.adaptation                # NLSY79 开发部分（1,845 人）

方法（除 recalibrated 外都不用 NLSY79 的结局）：
  unweighted              原做法：每个 HRS 参与者权重相同
  density_ratio           领域分类器密度比加权（99% 分位截断）
  density_ratio_tempered  密度比开平方（事先定为主方法）
  entropy_balance         让 HRS 加权均值与 NLSY79 一致
  cohort_restrict         只用出生年份落在 NLSY79 范围内的 HRS 配对训练
  drop_shifted            去掉差异最大的两个变量（出生年份、电话访谈）
  coral                   连续变量的均值和协方差对齐
  *_recalibrated          再用 NLSY79 结局做截距和斜率校正（有监督，交叉拟合）

每种方法的设置都由它自己加权后的 HRS 交叉验证决定。方法之间在同一算法内比较。
主比较事先定好：CatBoost、score 目标、density_ratio_tempered - unweighted、RMSE。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c
from . import weighting as w

PRIMARY_METHOD = 'density_ratio_tempered'
PRIMARY_LEARNER = 'catboost'
SHIFTED = ['birth_year', 'baseline_telephone']


def build_methods(hrs, target_x, features, seed):
    """返回 {方法名: (HRS 训练数据, 权重, 特征清单)}。target_x 只用自变量。"""
    base = c.person_weights(hrs)
    born = hrs.birth_year.between(target_x.birth_year.min(), target_x.birth_year.max()).to_numpy()
    restricted = hrs.loc[born].reset_index(drop=True)
    tempered = w.density_ratio(hrs, target_x, features, base, power=0.5, seed=seed)
    return {
        'unweighted': (hrs, base, features),
        'density_ratio': (hrs, w.density_ratio(hrs, target_x, features, base, power=1.0, seed=seed), features),
        'density_ratio_tempered': (hrs, tempered, features),
        'entropy_balance': (hrs, w.entropy_balance(hrs, target_x, features, base), features),
        'cohort_restrict': (restricted, c.person_weights(restricted), features),
        'drop_shifted': (hrs, base, [f for f in features if f not in SHIFTED]),
        'coral': (w.coral(hrs, target_x, features, base), base, features),
    }


def diagnostics(hrs, target_x, features, methods):
    rows = []
    for name, (frame, weights, _) in methods.items():
        if name == 'drop_shifted':
            continue
        smd = w.balance(frame, target_x, features, weights)
        rows.append({'method': name, 'hrs_pairs': len(frame), 'hrs_people': int(frame.person_id.nunique()),
                     'effective_pairs': round(w.effective_sample_size(weights), 1),
                     'max_weight': round(float(weights.max()), 2),
                     'mean_abs_smd': round(float(smd.mean()), 4), 'max_abs_smd': round(float(smd.max()), 4),
                     'largest_smd_feature': smd.idxmax()})
    return rows


def subgroup_table(nlsy, predictions, names):
    """主方法和原做法在各亚组里的 RMSE 与偏差。"""
    groups = {'female': nlsy.female.eq(1), 'male': nlsy.female.eq(0),
              'hispanic': nlsy.race3__1.eq(1), 'black': nlsy.race3__2.eq(1), 'other_race': nlsy.race3__3.eq(1),
              'baseline_score_le_14': nlsy[c.BASELINE].le(14), 'baseline_score_gt_14': nlsy[c.BASELINE].gt(14)}
    y, baseline = nlsy[c.TARGET].to_numpy(float), nlsy[c.BASELINE].to_numpy(float)
    rows = []
    for group, mask in groups.items():
        mask = mask.to_numpy()
        if mask.sum() < 50:
            continue
        for name in names:
            m = c.metrics(y[mask], baseline[mask], predictions[name][mask])
            rows.append({'group': group, 'n': int(mask.sum()), 'model': name,
                         'RMSE': round(m['RMSE'], 4), 'bias': round(m['bias'], 4)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true')
    parser.add_argument('--final', action='store_true', help='在锁定测试集上评估（定稿后只用一次）')
    parser.add_argument('--bootstrap', type=int, default=None)
    args = parser.parse_args()
    out = args.out or c.ROOT / 'runs/next_phase' / (
        'adaptation_rehearsal' if args.rehearsal else 'adaptation_final' if args.final else 'adaptation')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经有结果；换一个 --out，旧结果不覆盖。')

    hrs, nlsy, sets, config = c.load(args.final)
    features = list(sets['common_primary29'])
    grids = config['target_grids']          # CatBoost 和 ElasticNet 各 4 种设置
    draws = args.bootstrap or config['bootstrap_repeats']
    if args.rehearsal:
        nlsy = c.shuffle_outcomes(nlsy)
        hrs = hrs.loc[hrs.household_id.isin(sorted(hrs.household_id.unique())[::10])].reset_index(drop=True)
        grids = {k: {p: v[:1] for p, v in g.items()} for k, g in grids.items()}
        draws = 50
        print('彩排模式：结局已打乱，成绩没有意义\n', flush=True)
    seed = config['seed']
    target_x = c.nlsy_development().drop(columns=[c.TARGET])   # 权重计算拿不到结局

    methods = build_methods(hrs, target_x, features, seed)
    checks = diagnostics(hrs, target_x, features, methods)
    auc = w.domain_auc(hrs, target_x, features, c.person_weights(hrs), seed)
    print(f'区分 HRS 与 NLSY79 的 AUC = {auc:.3f}')
    print(pd.DataFrame(checks).to_string(index=False), flush=True)

    predictions, record = {}, []
    for method, (frame, weights, columns) in methods.items():
        for kind in c.TARGET_KINDS:
            for learner, grid in grids.items():
                params, rmse = c.cv_select(frame, columns, learner, grid, config, kind, weights)
                model = c.fit_model(frame, columns, learner, params, config, kind, weights)
                name = f'{method}__{kind}__{learner}'
                predictions[name] = c.predict_score(model, nlsy, kind)
                record.append({'model': name, 'params': params, 'weighted_hrs_cv_rmse': round(rmse, 4)})
                print(f'  {name}: 完成 {params}', flush=True)

    # 有监督的对照：原做法和主方法再做一次校正
    y = nlsy[c.TARGET].to_numpy(float)
    for method in ['unweighted', PRIMARY_METHOD]:
        for kind in c.TARGET_KINDS:
            for learner in grids:
                predictions[f'{method}_recalibrated__{kind}__{learner}'] = w.recalibrate(
                    y, predictions[f'{method}__{kind}__{learner}'], nlsy.household_id, seed)

    comparisons = [(f'unweighted__{name.split("__", 1)[1]}', name)
                   for name in predictions if not name.startswith('unweighted__')]
    results = c.bootstrap(nlsy, predictions, comparisons, draws, seed)
    primary = f'{PRIMARY_METHOD}__score__{PRIMARY_LEARNER} - unweighted__score__{PRIMARY_LEARNER}'
    groups = subgroup_table(nlsy, predictions, [f'unweighted__score__{PRIMARY_LEARNER}',
                                                f'{PRIMARY_METHOD}__score__{PRIMARY_LEARNER}'])

    out.mkdir(parents=True, exist_ok=True)
    ids = nlsy[['pair_id', 'person_id', 'household_id']]
    pd.concat([ids, pd.DataFrame(predictions)], axis=1).to_csv(out / 'predictions.csv.gz', index=False)
    c.write_json(out / 'summary.json', {
        'rehearsal': args.rehearsal, 'evaluated_on': 'locked_test' if args.final else 'development',
        'n_nlsy': len(nlsy), 'n_hrs_pairs': len(hrs), 'seed': seed, 'bootstrap_repeats': draws,
        'primary_comparison': primary, 'domain_auc': round(auc, 4), 'weight_diagnostics': checks,
        'hrs_cv': record, 'subgroups': groups, **results})

    print('\nNLSY79 上的成绩：')
    print(c.table(results['models'], ['RMSE', 'MAE', 'bias', 'R2_score', 'R2_change', 'slope_score']))
    print('\n主比较：', next(r for r in results['comparisons'] if r['comparison'] == primary))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
