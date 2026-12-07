"""补充分析（是/否版本，8 年）：B_score、B_change 换成 8 年分数模型给的 S_score、S_delta 后重跑并对答案。

运行方法（在 part2 环境里，先跑完 cls_evaluate.py 和 score8_method1.py）：
    python cls_evaluate_s8.py --rehearsal   # 彩排：把真实结局打乱后试跑，只检查脚本能不能跑通
    python cls_evaluate_s8.py               # 正式对答案。只跑一次

为什么要做：cls_method2.py / cls_evaluate.py 里 B_score、B_change 用的 S_score、S_delta 来自东阳 4-16 年的分数模型
（runs/main/transfer），当时还没有 8 年的。score8_method1.py 做出了 8 年的（runs/score8/transfer），这里换上去重跑。
主要结果（CatBoost B_prob 对 A）不受影响，这里的结果只当补充，原来的结果文件不动，另存到 runs/cls8/evaluate_s8/。

做法和 cls_evaluate.py 完全相同，只多了两个变量组合：
  B_score8  = A + 8 年的 S_score
  B_change8 = A + 8 年的 S_delta
  - 交叉验证（5 份 x 10 轮）：分法、种子都和 cls_evaluate.py 一样，所以 A 的预测直接读它存下的
    runs/cls8/evaluate/progress/，并核对每个人分到的份完全相同。彩排时分法会变，A 也一起重跑。
  - 锁住的 224 人：照 cls_method2.py，只用练习部分 893 人训练、挑设置、定阈值，再给 224 人算预测；
    A 的预测读 runs/cls8/method2/locked_predictions.csv。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from cls_evaluate import CV_FOLDS, CV_REPEATS, METRICS, corrected_t_test, evaluate, train_and_predict
from cls_method1 import CONFIG, CUTOFF, DATA, HORIZON, MAX_MISSING, drop_high_missing, fixed_horizon
from part2_models.data import load_data
from part2_models.store import verify_stage

NEW = {'B_score8': 'S_score8', 'B_change8': 'S_delta8'}


def feature_sets(train, sets):
    """缺失太多的变量只按训练部分来定，和 cls_method2.py / cls_evaluate.py 一样。"""
    common, _ = drop_high_missing(train, list(sets['common_primary29']))
    additional, _ = drop_high_missing(train, list(sets['nlsy_additional82']))
    a = common + additional
    return {'A': a, **{variant: a + [column] for variant, column in NEW.items()}}


def repeated_cv(nlsy, sets, grids, config, repeats, progress, saved_a):
    """新组合的重复交叉验证；saved_a 不为空时，A 读 cls_evaluate.py 的存档，否则一起重跑。"""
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
            variants = feature_sets(train, sets)
            for learner, grid in grids.items():
                for variant, features in variants.items():
                    if variant == 'A' and saved_a is not None:
                        continue
                    prob, label = train_and_predict(train, test, features, learner, grid, config)
                    out.loc[out.index[test_ids], f'{learner}_{variant}_prob'] = prob
                    out.loc[out.index[test_ids], f'{learner}_{variant}_label'] = label
            print(f'第 {repeat + 1} 轮第 {fold + 1} 份完成', flush=True)
        if saved_a is not None:
            old = pd.read_csv(saved_a / f'cv_repeat{repeat}.csv.gz')
            assert old.pair_id.tolist() == out.pair_id.tolist(), 'Saved A predictions do not match the data'
            assert old.fold.tolist() == out.fold.tolist(), 'Folds differ from cls_evaluate.py'
            for learner in grids:
                for kind in ['prob', 'label']:
                    out[f'{learner}_A_{kind}'] = old[f'{learner}_A_{kind}']
        assert out.notna().all().all() and out.fold.ge(0).all(), 'Incomplete cross-validation predictions'
        pending = path.with_name('pending_' + path.name)
        out.to_csv(pending, index=False)
        pending.rename(path)
        results.append(out)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', type=Path, default=Path('runs/cls8/evaluate'))
    parser.add_argument('--method2', type=Path, default=Path('runs/cls8/method2'))
    parser.add_argument('--transfer', type=Path, default=Path('runs/score8/transfer'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='彩排：打乱真实结局试跑，只检查脚本能不能跑通')
    args = parser.parse_args()
    out = args.out or Path('runs/cls8/evaluate_s8_rehearsal' if args.rehearsal else 'runs/cls8/evaluate_s8')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经对过答案了。对答案只做一次，不覆盖旧结果。')

    config = json.loads(Path(CONFIG).read_text())
    verify_stage(args.transfer)
    assert json.loads((args.evaluate / 'summary.json').read_text())['rehearsal'] is False
    frames, spec = load_data(DATA)
    sets = spec['features']['feature_sets']
    nlsy = fixed_horizon(frames['NLSY79'])
    transfer = pd.read_csv(args.transfer / 'transfer_predictions.csv.gz')
    assert transfer.pair_id.tolist() == nlsy.pair_id.tolist(), 'Transfer predictions do not match the data'
    nlsy['S_score8'], nlsy['S_delta8'] = transfer.S_score.to_numpy(), transfer.S_delta.to_numpy()

    # 锁住的 224 人：先只用练习部分训练、算预测（这一步不看考卷答案）
    dev = nlsy.loc[nlsy.analysis_role.eq('development')].reset_index(drop=True)
    dev['y'] = (dev.outcome_cognition27 <= CUTOFF).astype(int)
    test = nlsy.loc[nlsy.analysis_role.eq('locked_test')].reset_index(drop=True)
    grids, cv_repeats, bootstrap_repeats = config['target_grids'], CV_REPEATS, config['bootstrap_repeats']
    if args.rehearsal:
        grids = {learner: {name: values[:1] for name, values in grid.items()} for learner, grid in grids.items()}
        cv_repeats, bootstrap_repeats = 1, 50
    locked = pd.read_csv(args.method2 / 'locked_predictions.csv')
    assert locked.pair_id.tolist() == test.pair_id.tolist(), 'Locked predictions do not match the data'
    variants = feature_sets(dev, sets)
    for learner, grid in grids.items():
        for variant in NEW:
            prob, label = train_and_predict(dev, test, variants[variant], learner, grid, config)
            locked[f'{learner}_{variant}_prob'], locked[f'{learner}_{variant}_label'] = prob, label
    print('锁住的 224 人：新组合的预测算好了', flush=True)

    # 这里开始读 NLSY79 的真实结局
    nlsy['y'] = (nlsy.outcome_cognition27 <= CUTOFF).astype(int)
    if args.rehearsal:
        nlsy['y'] = np.random.default_rng(0).permutation(nlsy.y.to_numpy())
        print('彩排模式：真实结局已被打乱，下面的成绩没有意义，只用来检查脚本\n', flush=True)
    y, households, seed = nlsy.y.to_numpy(), nlsy.household_id.to_numpy(), config['seed']
    names = [f'{learner}_{variant}' for learner in grids for variant in ['A', *NEW]]
    comparisons = [(f'{learner}_A', f'{learner}_{variant}') for learner in grids for variant in NEW]

    results = repeated_cv(nlsy, sets, grids, config, cv_repeats, out / 'progress',
                          None if args.rehearsal else args.evaluate / 'progress')
    models2 = {name: [(r[name + '_prob'].to_numpy(), r[name + '_label'].to_numpy()) for r in results] for name in names}
    rows2, compare2, info2 = evaluate('method2_repeated_cv', y, households, models2, comparisons,
                                      bootstrap_repeats, seed)
    tests = [corrected_t_test(y, results, first, second) for first, second in comparisons]

    locked = locked.merge(nlsy[['pair_id', 'y']], on='pair_id', validate='one_to_one')
    models3 = {name: [(locked[name + '_prob'].to_numpy(), locked[name + '_label'].to_numpy())] for name in names}
    rows3, compare3, info3 = evaluate('method2_locked_test', locked.y.to_numpy(), locked.household_id.to_numpy(),
                                      models3, comparisons, bootstrap_repeats, seed)

    out.mkdir(parents=True, exist_ok=True)
    model_table, comparison_table = pd.DataFrame(rows2 + rows3), pd.DataFrame(compare2 + compare3)
    model_table.to_csv(out / 'model_metrics.csv', index=False)
    comparison_table.to_csv(out / 'comparisons.csv', index=False)
    pd.DataFrame(tests).to_csv(out / 'cv_corrected_t_tests.csv', index=False)
    locked.drop(columns='y').to_csv(out / 'locked_predictions.csv', index=False)
    (out / 'summary.json').write_text(json.dumps({
        'rehearsal': args.rehearsal, 'cutoff': CUTOFF, 'horizon_years': HORIZON, 'max_missing': MAX_MISSING,
        'purpose': 'Supplement: B_score and B_change rerun with S_score / S_delta from the 8-year score models '
                   '(runs/score8/transfer) instead of the 4-16-year ones',
        'method2_cv': {'design': f'same folds as cls_evaluate.py ({CV_FOLDS}-fold x {cv_repeats}); '
                                 'A predictions reused from it', **info2},
        'method2_locked_test': {'design': 'development-trained, scored on locked_test, as cls_method2.py', **info3},
        'metrics': METRICS, 'bootstrap': 'Paired household resampling, percentile 95% interval', 'seed': seed},
        indent=2, ensure_ascii=False))

    pd.set_option('display.width', 200)
    print('\n各模型的 AUROC：')
    print(model_table.loc[model_table.metric.eq('AUROC')].round(4).to_string(index=False))
    print('\n比较（后者减前者）的 AUROC 差值：')
    print(comparison_table.loc[comparison_table.metric.eq('AUROC')].round(4).to_string(index=False))
    print('\n校正 t 检验：')
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
