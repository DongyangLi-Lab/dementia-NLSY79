"""方法一 4-16 年版本的对答案：HRS 训练的模型在全部 NLSY79（2,305 人）上的成绩。

运行方法（在 part2 环境里）：
    python cls_evaluate_4_16.py --rehearsal   # 彩排：打乱真实结局试跑
    python cls_evaluate_4_16.py               # 正式对答案，只跑一次

4-16 年的冠军模型预测是早先跑好的（runs/cls/method1/，那时的脚本还没有对照机器）。
这里先按 cls_method1.py 同样的做法补上对照机器（只用基线认知和年龄，在 4-16 年的 HRS 上
交叉验证定阈值，再用全部 HRS 训练），然后用 cls_evaluate.py 同样的算分办法对答案。
方法二只在 8 年的样本里做，这里不涉及。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cls_evaluate import evaluate
from cls_method1 import (CONFIG, CUTOFF, DATA, REFERENCE_FEATURES, FittedClassifier, best_f1_threshold,
                         cross_validate)
from part2_models.data import load_data, pair_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method1', type=Path, default=Path('runs/cls/method1'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--rehearsal', action='store_true', help='彩排：打乱真实结局试跑，只检查脚本能不能跑通')
    args = parser.parse_args()
    out = args.out or Path('runs/cls/evaluate_method1_rehearsal' if args.rehearsal else 'runs/cls/evaluate_method1')
    if (out / 'summary.json').exists():
        raise SystemExit(f'{out} 已经对过答案了。对答案只做一次，不覆盖旧结果。')

    config = json.loads(Path(CONFIG).read_text())
    frames, _ = load_data(DATA)
    hrs, nlsy = frames['HRS'].reset_index(drop=True), frames['NLSY79'].reset_index(drop=True)
    method1 = pd.read_csv(args.method1 / 'nlsy_predictions.csv')
    assert method1.pair_id.tolist() == nlsy.pair_id.tolist(), 'Method 1 predictions do not match the data'
    selection = json.loads((args.method1 / 'selection.json').read_text())

    # 补上对照机器：只用 HRS，和 cls_method1.py 的做法一样
    hrs['y'] = (hrs.outcome_cognition27 <= CUTOFF).astype(int)
    weights = pair_weights(hrs)
    reference_cv = cross_validate(hrs, REFERENCE_FEATURES, 'reference', {}, config)
    reference_auroc = roc_auc_score(hrs.y, reference_cv, sample_weight=weights)
    reference_threshold = best_f1_threshold(hrs.y, reference_cv, weights)
    reference = FittedClassifier('reference', REFERENCE_FEATURES, {}, config['seed'], config['threads'])
    reference.fit(hrs, hrs.y, weights)
    reference_prob = reference.predict_proba(nlsy)
    reference_label = (reference_prob >= reference_threshold).astype(int)
    print(f'对照机器  HRS 交叉验证 AUROC={reference_auroc:.4f}  F1 阈值={reference_threshold}', flush=True)

    # 这里第一次读 NLSY79 的真实结局
    y = (nlsy.outcome_cognition27 <= CUTOFF).astype(int).to_numpy()
    repeats = config['bootstrap_repeats']
    if args.rehearsal:
        y, repeats = np.random.default_rng(0).permutation(y), 50
        print('彩排模式：真实结局已被打乱，下面的成绩没有意义，只用来检查脚本\n', flush=True)
    models = {'method1': [(method1.S_prob.to_numpy(), method1.predicted_impaired.to_numpy())],
              'reference': [(reference_prob, reference_label)]}
    rows, comparisons, info = evaluate('method1_all_nlsy_4_16y', y, nlsy.household_id.to_numpy(), models,
                                       [('reference', 'method1')], repeats, config['seed'])

    out.mkdir(parents=True, exist_ok=True)
    model_table, comparison_table = pd.DataFrame(rows), pd.DataFrame(comparisons)
    model_table.to_csv(out / 'model_metrics.csv', index=False)
    comparison_table.to_csv(out / 'comparisons.csv', index=False)
    pd.DataFrame({'pair_id': nlsy.pair_id, 'reference_prob': reference_prob,
                  'reference_impaired': reference_label}).to_csv(out / 'reference_predictions.csv', index=False)
    (out / 'summary.json').write_text(json.dumps({
        'rehearsal': args.rehearsal, 'cutoff': CUTOFF, 'horizon_years': '4-16',
        'method1': {'winner': selection['winner'], 'params': selection['params'],
                    'hrs_cv_auroc': selection['hrs_cv_auroc'], 'threshold': selection['threshold']},
        'reference': {'features': REFERENCE_FEATURES, 'hrs_cv_auroc': reference_auroc,
                      'threshold': reference_threshold},
        'bootstrap': 'Paired household resampling, percentile 95% interval', 'seed': config['seed'], **info},
        indent=2, ensure_ascii=False))
    pd.set_option('display.width', 200)
    print(model_table.round(4).to_string(index=False))
    print(comparison_table.round(4).to_string(index=False))
    print('\n结果已保存到', out)


if __name__ == '__main__':
    main()
