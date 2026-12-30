"""方法二（是/否版本）：在 NLSY79 上训练机器 A 和 B，B 比 A 多一条"HRS 带来的信息"。

运行方法（在 part2 环境里，先跑完 cls_method1.py）：
    python cls_method2.py

结构照搬东阳 workflow.py 里的 target()：
  - 只用 NLSY79 的练习部分（analysis_role = development，8 年那一组里有 893 人）训练、挑设置
  - 锁住的 224 人（locked_test）只让机器猜，不对答案；对答案留到最后一步
  - 试用清单、随机种子、线程数：读东阳的 planning/experiment_config.json 里的 target_grids
  - 数据预处理：和方法一一样，借用东阳的 FittedRegressor.design()

几个版本的机器（"变量"指放进去的资料）：
  C        ：两个调查共有的 29 个变量
  A        ：C + NLSY79 独有的变量（82 个里去掉缺失超过一半的 16 个，剩 66 个；A 一共 95 个）
  B_prob   ：A + 方法一算出的受损概率（主分析，学姐 12 月 3 日邮件）
  B_score  ：A + 东阳 HRS 模型预测的分数（敏感性分析）
  B_change ：A + 东阳 HRS 轨迹模型算的预期变化（敏感性分析）

缺失比例只在练习部分上数，不看锁住的人。
注意：B_score 和 B_change 用的 S_score、S_delta 来自东阳在 4-16 年 HRS 上训练的模型（runs/main/transfer）。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cls_method1 import (CONFIG, CUTOFF, DATA, HORIZON, MAX_MISSING, FittedClassifier, best_f1_threshold,
                         drop_high_missing, fixed_horizon, settings)
from part2_models.data import load_data


def cross_validate(dev, features, learner, params, config):
    """在练习部分里做按家庭分组的交叉验证，返回每个人的"小测验"受损概率。"""
    prob = np.full(len(dev), np.nan)
    for fold in sorted(dev.cv_fold5.unique()):
        train = dev.loc[dev.cv_fold5.ne(fold)]
        mask = dev.cv_fold5.eq(fold).to_numpy()
        test = dev.loc[mask]
        assert not set(train.household_id) & set(test.household_id), 'Household leakage'
        model = FittedClassifier(learner, features, params, config['seed'], config['threads'])
        model.fit(train, train.y)  # NLSY 每人只有一对，不需要权重（和东阳一样）
        prob[mask] = model.predict_proba(test)
    assert np.isfinite(prob).all(), 'Incomplete out-of-fold predictions'
    return prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method1', type=Path, default=Path('runs/cls8/method1'))
    parser.add_argument('--transfer', type=Path, default=Path('runs/main/transfer'))
    parser.add_argument('--out', type=Path, default=Path('runs/cls8/method2'))
    args = parser.parse_args()

    config = json.loads(Path(CONFIG).read_text())
    frames, spec = load_data(DATA)

    # 把 HRS 带来的三种信息接到 NLSY 每个人身上
    nlsy = fixed_horizon(frames['NLSY79'])  # 只用 8 年那一组
    s_prob = pd.read_csv(args.method1 / 'nlsy_predictions.csv')[['pair_id', 'S_prob']]
    dongyang = pd.read_csv(args.transfer / 'transfer_predictions.csv.gz')[['pair_id', 'S_score', 'S_delta']]
    nlsy = nlsy.merge(s_prob, on='pair_id', validate='one_to_one').merge(dongyang, on='pair_id', validate='one_to_one')
    assert nlsy[['S_prob', 'S_score', 'S_delta']].notna().all().all(), 'Missing transferred predictions'

    # 第 1 步：贴标签。练习部分要用标签训练；考卷部分的标签这里不使用
    dev = nlsy.loc[nlsy.analysis_role.eq('development')].reset_index(drop=True)
    dev['y'] = (dev.outcome_cognition27 <= CUTOFF).astype(int)
    test = nlsy.loc[nlsy.analysis_role.eq('locked_test')].reset_index(drop=True)
    print(f'练习部分 {len(dev)} 人（其中受损 {dev.y.sum()} 人）；考卷 {len(test)} 人（只猜，不对答案）\n')

    sets = spec['features']['feature_sets']
    common, dropped_common = drop_high_missing(dev, list(sets['common_primary29']))
    additional, dropped_additional = drop_high_missing(dev, list(sets['nlsy_additional82']))
    dropped = {**dropped_common, **dropped_additional}
    print(f'共有变量 {len(common)} 个，NLSY79 独有变量 {len(additional)} 个；因缺失太多去掉 {len(dropped)} 个\n')
    variants = {'C': common, 'A': common + additional,
                'B_prob': common + additional + ['S_prob'],
                'B_score': common + additional + ['S_score'],
                'B_change': common + additional + ['S_delta']}

    rows, info = [], {}
    output = test[['pair_id', 'person_id', 'household_id', 'followup_band', 'followup_years']].copy()
    for learner, grid in config['target_grids'].items():             # 东阳的试用清单
        for variant, features in variants.items():
            # 第 2 步：每种设置做一次交叉验证，按 AUROC 挑最好的
            best = None
            for params in settings(grid):
                prob = cross_validate(dev, features, learner, params, config)
                auroc = roc_auc_score(dev.y, prob)
                if best is None or auroc > best['AUROC']:
                    best = {'params': params, 'AUROC': auroc, 'AUPRC': average_precision_score(dev.y, prob), 'prob': prob}
            # 第 3 步：用交叉验证结果定阈值
            threshold = best_f1_threshold(dev.y, best['prob'], None)
            # 第 4 步：用全部练习部分重新训练，然后让机器猜考卷上的人
            final = FittedClassifier(learner, features, best['params'], config['seed'], config['threads'])
            final.fit(dev, dev.y)
            name = f'{learner}_{variant}'
            output[name + '_prob'] = final.predict_proba(test)
            output[name + '_label'] = (output[name + '_prob'] >= threshold).astype(int)
            rows.append({'learner': learner, 'variant': variant, 'params': json.dumps(best['params']),
                         'dev_cv_AUROC': best['AUROC'], 'dev_cv_AUPRC': best['AUPRC'], 'threshold': threshold})
            info[name] = {'params': best['params'], 'threshold': threshold}
            print(f"{learner:>10} {variant:<8} 练习部分交叉验证 AUROC={best['AUROC']:.4f}  "
                  f"AUPRC={best['AUPRC']:.4f}  阈值={threshold}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / 'dev_cv_results.csv', index=False)
    output.to_csv(args.out / 'locked_predictions.csv', index=False)  # 只有预测，没有真实结果
    (args.out / 'selection.json').write_text(json.dumps(
        {'models': info, 'cutoff': CUTOFF, 'horizon_years': HORIZON, 'main_analysis': 'B_prob',
         'S_prob_from': json.loads((args.method1 / 'selection.json').read_text())['winner'],
         'max_missing': MAX_MISSING, 'dropped_features': dropped,
         'n_features': {name: len(features) for name, features in variants.items()}, 'n_development': len(dev),
         'n_locked_test': len(test), 'test_outcomes_used': False}, indent=2, ensure_ascii=False))
    print('\n结果已保存到', args.out, '（考卷的真实结果没有被使用）')


if __name__ == '__main__':
    main()
