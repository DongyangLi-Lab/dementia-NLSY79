"""分数版本的方法二，8 年：在 NLSY79 里比较 A（自己的变量）和 B（A + HRS 给的分数），预测 8 年后得几分。

运行方法（在 part2 环境里，先跑完 score8_method1.py）：
    python score8_method2.py

做法照搬东阳 part2_models/workflow.py 的 target 一步，直接调用他的 train_one，
设置都读他的 planning/experiment_config.json（target_grids、按 RMSE 挑设置）。
和他的版本只有三处不同：
  - 只用 8 年那一组：练习部分 893 人，锁住的考卷 224 人
  - S_score、S_delta 来自 score8_method1.py（8 年 HRS 训练的模型）
  - 练习部分里缺失超过 50% 的变量不用（和 cls_method2.py 相同：82 个 NLSY79 独有变量去掉 16 个）
这个脚本只在练习部分训练，给锁住的 224 人算出预测后存起来，不看他们的真实分数。
"""
import json
from pathlib import Path

import pandas as pd

from cls_method1 import CONFIG, DATA, HORIZON, MAX_MISSING, drop_high_missing, fixed_horizon
from part2_models.data import load_data, sha256
from part2_models.store import finish_stage, start_stage, verify_stage, write_json
from part2_models.workflow import train_one

TRANSFER = Path('runs/score8/transfer')
OUT = Path('runs/score8/target')


def main():
    config = json.loads(Path(CONFIG).read_text())
    verify_stage(TRANSFER)
    if not start_stage(OUT, {'stage': 'score8_target', 'data_sha256': sha256(DATA), 'config': config,
                             'horizon_years': HORIZON, 'max_missing': MAX_MISSING,
                             'transfer_manifest_sha256': sha256(TRANSFER/'_SUCCESS.json')}):
        return
    frames, spec = load_data(DATA)
    predictions = pd.read_csv(TRANSFER/'transfer_predictions.csv.gz')
    nlsy = fixed_horizon(frames['NLSY79']).merge(predictions[['pair_id', 'S_score', 'S_delta']], on='pair_id',
                                                 how='left', validate='one_to_one')
    assert nlsy[['S_score', 'S_delta']].notna().all().all(), 'Missing transferred predictions'
    development = nlsy.loc[nlsy.analysis_role.eq('development')].reset_index(drop=True)
    test = nlsy.loc[nlsy.analysis_role.eq('locked_test')].reset_index(drop=True)
    sets = spec['features']['feature_sets']
    common, dropped_common = drop_high_missing(development, list(sets['common_primary29']))
    additional, dropped_additional = drop_high_missing(development, list(sets['nlsy_additional82']))
    variants = {'C': common, 'A': common+additional,
                'B_score': common+additional+['S_score'], 'B_change': common+additional+['S_delta']}
    print(f'8 年：练习部分 {len(development)} 人，锁住的考卷 {len(test)} 人；'
          f'A 有 {len(common)+len(additional)} 个变量（去掉 {len(dropped_common)+len(dropped_additional)} 个）', flush=True)

    output = test[['pair_id', 'person_id', 'household_id', 'followup_band', 'followup_years']].copy()
    summary = []
    for learner, grid in config['target_grids'].items():
        for variant, features in variants.items():
            model, score = train_one(development, features, learner, grid, config, False,
                                     OUT/learner/variant, learner+'_'+variant,
                                     {'transfer_manifest_sha256': sha256(TRANSFER/'_SUCCESS.json')})
            output[learner+'_'+variant] = model.predict(test.loc[:, features])
            summary.append({'learner': learner, 'variant': variant, **score})
    output.to_csv(OUT/'locked_predictions.csv.gz', index=False)
    write_json(OUT/'selection.json', {
        'development_cv': summary, 'primary_learner': config['primary_target_learner'],
        'primary_variant': config['primary_increment'], 'horizon_years': HORIZON, 'max_missing': MAX_MISSING,
        'dropped_features': {**dropped_common, **dropped_additional}, 'n_features_A': len(common)+len(additional),
        'n_development': len(development), 'n_locked_test': len(test), 'pilot': False, 'test_outcomes_used': False})
    finish_stage(OUT)
    table = pd.DataFrame(summary).pivot(index='variant', columns='learner', values='RMSE').loc[list(variants)]
    print('\n练习部分交叉验证 RMSE（越小越好）：')
    print(table.round(4).to_string())
    print('\n结果已保存到', OUT)


if __name__ == '__main__':
    main()
