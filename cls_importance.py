"""方法一冠军模型（8 年，CatBoost）的变量重要性：SHAP。只用预测变量，不看 NLSY79 的真实结局。

运行方法（在 part2 环境里，先跑完 cls_method1.py）：
    python cls_importance.py

做法：
  - 按 cls_method1.py 最后一步同样的设置，用全部 8 年 HRS 重新训练冠军（selection.json 里的设置、pair_weights），
    并核对它给 NLSY79 的预测和 runs/cls8/method1/nlsy_predictions.csv 里的完全相同。
  - 用 CatBoost 自带的 SHAP（get_feature_importance type='ShapValues'），单位是 log-odds。
  - 预处理会把一个变量拆成几列（缺失指示列、分类变量的各个类别），这里把同一个原始变量的几列 SHAP 加起来，
    再对人取绝对值的平均：HRS 按 pair_weights 加权，NLSY79 每人一行不加权。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool

from cls_method1 import CONFIG, CUTOFF, DATA, FittedClassifier, fixed_horizon
from part2_models.data import load_data, pair_weights

METHOD1 = Path('runs/cls8/method1')
OUT = Path('runs/cls8/importance')


def original_variable(column, parents):
    """把预处理后的列名对回原始变量名。"""
    kind, name = column.split('__', 1)
    if name.startswith('missingindicator_'):
        return name[len('missingindicator_'):]
    if kind == 'categorical':
        return max((p for p in parents if name.startswith(p + '_')), key=len)
    return name


def main():
    config = json.loads(Path(CONFIG).read_text())
    selection = json.loads((METHOD1 / 'selection.json').read_text())
    assert selection['winner'] == 'catboost'
    frames, _ = load_data(DATA)
    hrs, nlsy = fixed_horizon(frames['HRS']), fixed_horizon(frames['NLSY79'])
    y = (hrs.outcome_cognition27 <= CUTOFF).astype(int)
    weights = pair_weights(hrs)

    model = FittedClassifier('catboost', selection['features'], selection['params'], config['seed'], config['threads'])
    model.fit(hrs, y, weights)
    saved = pd.read_csv(METHOD1 / 'nlsy_predictions.csv')
    assert saved.pair_id.tolist() == nlsy.pair_id.tolist()
    gap = np.max(np.abs(model.predict_proba(nlsy) - saved.S_prob.to_numpy()))
    assert gap < 1e-9, f'Refitted model differs from the saved one (max gap {gap})'
    print('重新训练的模型和原来的一致（NLSY79 预测最大差异', gap, '）', flush=True)

    columns = model.preprocessor.get_feature_names_out()
    parents = list(model.frame(hrs.iloc[:5]).columns)
    mapping = [original_variable(c, parents) for c in columns]
    rows = {}
    for cohort, frame, w in [('HRS', hrs, weights), ('NLSY79', nlsy, None)]:
        z = model.design(frame)
        shap = model.model.get_feature_importance(Pool(z), type='ShapValues')[:, :-1]
        by_variable = pd.DataFrame(shap, columns=columns).T.groupby(mapping, sort=False).sum().T
        rows[cohort] = by_variable.abs().apply(lambda col: np.average(col, weights=w))
    table = pd.DataFrame({'mean_abs_shap_HRS': rows['HRS'], 'mean_abs_shap_NLSY79': rows['NLSY79']})
    table['share_HRS'] = table.mean_abs_shap_HRS / table.mean_abs_shap_HRS.sum()
    table['share_NLSY79'] = table.mean_abs_shap_NLSY79 / table.mean_abs_shap_NLSY79.sum()
    table = table.sort_values('mean_abs_shap_HRS', ascending=False).rename_axis('variable').reset_index()
    table.insert(0, 'rank', range(1, len(table) + 1))

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / 'shap_importance.csv', index=False)
    (OUT / 'summary.json').write_text(json.dumps({
        'model': 'Method 1 winner, 8-year sample', 'learner': 'catboost', 'params': selection['params'],
        'trained_on': f'all 8-year HRS pairs ({len(hrs)}), pair_weights',
        'refit_matches_saved_predictions': True, 'shap': 'CatBoost ShapValues (log-odds scale)',
        'aggregation': 'SHAP summed over the preprocessed columns of each original variable, then mean absolute value '
                       '(HRS weighted by pair_weights; NLSY79 unweighted)',
        'nlsy_outcomes_used': False}, indent=2, ensure_ascii=False))
    pd.set_option('display.width', 200)
    print(table.round(4).to_string(index=False))
    print('\n结果已保存到', OUT)


if __name__ == '__main__':
    main()
