"""分数版本的方法一，8 年：在 HRS 上训练"8 年后得几分"的模型，再给 NLSY79 每个人打分（S_score、S_delta）。

运行方法（在 part2 环境里）：
    python score8_method1.py

做法照搬东阳 part2_models/workflow.py 的 source 和 transfer 两步，直接调用他的 train_one，
设置都读他的 planning/experiment_config.json（endpoint_grids、trajectory_grid、按 RMSE 挑冠军）。
和他的版本只有两处不同：
  - 只用 8 年那一组（结局调查年份 - 基线调查年份 = 8），和 cls_method1.py 相同，HRS 10,665 对，NLSY79 1,117 人
  - 训练数据里缺失超过 50% 的变量不用（和 cls_method1.py 相同；29 个共有变量在 8 年 HRS 里一个都不会被去掉）
这个脚本不看 NLSY79 的真实结局，只输出预测。东阳 4-16 年的结果在 runs/main/，不会被覆盖。
"""
import json
from pathlib import Path

import pandas as pd

from cls_method1 import CONFIG, DATA, HORIZON, MAX_MISSING, drop_high_missing, fixed_horizon
from part2_models.data import TARGET, load_data, pair_weights, sha256
from part2_models.evaluation import metrics
from part2_models.store import finish_stage, load_model, start_stage, write_json
from part2_models.workflow import train_one

OUT = Path('runs/score8')


def source(hrs, features, dropped, config, out):
    """东阳的 source：三种机器挑冠军（看 RMSE），再练变化量模型和对照机器。"""
    if not start_stage(out, {'stage': 'score8_source', 'data_sha256': sha256(DATA), 'config': config,
                             'horizon_years': HORIZON, 'max_missing': MAX_MISSING}):
        return
    selected = []
    for learner, grid in config['endpoint_grids'].items():
        _, score = train_one(hrs, features, learner, grid, config, True, out/'endpoint'/learner, learner)
        selected.append({'learner': learner, **score})
    winner = min(selected, key=lambda row: row['RMSE'])['learner']
    _, trajectory_score = train_one(hrs, features, 'trajectory', config['trajectory_grid'], config, True,
                                    out/'trajectory', 'conditional_change')
    simple = ['baseline_cognition27', 'age_years', 'followup_years']
    _, simple_score = train_one(hrs, simple, 'ridge', {'alpha': [1e-6]}, config, True, out/'simple', 'simple_reference')
    write_json(out/'selection.json', {
        'endpoint_winner': winner, 'endpoint_cv': selected, 'trajectory_cv': trajectory_score,
        'simple_cv': simple_score, 'persistence_cv': metrics(hrs[TARGET], hrs.baseline_cognition27, pair_weights(hrs)),
        'feature_set': config['source_feature_set'], 'features': features, 'dropped_features': dropped,
        'horizon_years': HORIZON, 'hrs_pairs': len(hrs), 'hrs_people': int(hrs.person_id.nunique()), 'pilot': False})
    finish_stage(out)


def transfer(nlsy, source_dir, out):
    """东阳的 transfer：用 HRS 练好的模型给 NLSY79 每个人打分。只用预测变量，不看结局。"""
    if not start_stage(out, {'stage': 'score8_transfer', 'data_sha256': sha256(DATA),
                             'source_manifest_sha256': sha256(source_dir/'_SUCCESS.json')}):
        return
    selection = json.loads((source_dir/'selection.json').read_text())
    paths = {'S_score': source_dir/'endpoint'/selection['endpoint_winner']/'model',
             'trajectory_endpoint': source_dir/'trajectory/model', 'simple_prediction': source_dir/'simple/model'}
    predictions = nlsy[['pair_id', 'person_id', 'household_id', 'cv_fold5', 'analysis_role',
                        'followup_years', 'followup_band']].copy()
    provenance = {}
    for column, directory in paths.items():
        model, info = load_model(directory)
        predictions[column] = model.predict(nlsy.loc[:, model.features])
        provenance[column] = info['pipeline_sha256']
    predictions['S_delta'] = predictions.trajectory_endpoint - nlsy.baseline_cognition27
    predictions['endpoint_delta'] = predictions.S_score - nlsy.baseline_cognition27
    predictions['persistence_prediction'] = nlsy.baseline_cognition27
    predictions.to_csv(out/'transfer_predictions.csv.gz', index=False)
    write_json(out/'prediction_manifest.json', {'model_sha256': provenance, 'rows': len(predictions),
               'horizon_years': HORIZON, 'pilot': False, 'outcomes_used_for_fit_or_selection': False})
    finish_stage(out)


def main():
    config = json.loads(Path(CONFIG).read_text())
    frames, spec = load_data(DATA)
    hrs, nlsy = fixed_horizon(frames['HRS']), fixed_horizon(frames['NLSY79'])
    features = list(spec['features']['feature_sets'][config['source_feature_set']])
    features, dropped = drop_high_missing(hrs, features)
    print(f'8 年：HRS {len(hrs)} 对 / {hrs.person_id.nunique()} 人，NLSY79 {len(nlsy)} 人；'
          f'{len(features)} 个变量，去掉 {len(dropped)} 个', flush=True)
    source(hrs, features, dropped, config, OUT/'source')
    transfer(nlsy, OUT/'source', OUT/'transfer')
    selection = json.loads((OUT/'source/selection.json').read_text())
    print('\nHRS 交叉验证（越小越好的是 RMSE）：')
    rows = [{'model': row['learner'], 'RMSE': row['RMSE'], 'R2': row['R2']} for row in selection['endpoint_cv']]
    rows += [{'model': name, 'RMSE': selection[key]['RMSE'], 'R2': selection[key]['R2']}
             for name, key in [('trajectory', 'trajectory_cv'), ('simple', 'simple_cv'), ('persistence', 'persistence_cv')]]
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print('冠军：', selection['endpoint_winner'], '\n结果已保存到', OUT)


if __name__ == '__main__':
    main()
