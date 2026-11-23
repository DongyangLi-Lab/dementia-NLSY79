"""方法一（是/否版本）：在 HRS 上训练"会不会认知受损"的模型，再给 NLSY79 每个人算受损概率。

运行方法（在 part2 环境里）：
    python cls_method1.py

和东阳的版本保持一致的地方：
  - 数据预处理：直接借用东阳的 FittedRegressor.design()（补缺失值、统一尺度、分组变量处理）
  - 试用清单、随机种子、线程数：直接读东阳的 planning/experiment_config.json
  - 机器的固定设置：照抄东阳 estimators.py 里的写法
不同的地方（因为问题从"几分"变成了"是/否"）：
  - 机器换成对应的分类版本：ElasticNet -> 弹性网逻辑回归，CatBoostRegressor -> CatBoostClassifier，
    LGBMRegressor -> LGBMClassifier
  - 挑机器看 AUROC（学姐文档的要求），不看 RMSE
  - 阈值按 HRS 交叉验证里 F1 最高来定（学姐文档的要求）

这个脚本不会看 NLSY79 的真实结局，只输出预测。对答案留到最后一步。
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from part2_models.data import load_data, pair_weights
from part2_models.estimators import FittedRegressor

DATA = 'local_data/02_model_ready_cohort_pairs_v1.zip'
CONFIG = 'planning/experiment_config.json'  # 东阳的正式实验配置
CUTOFF = 11  # 结局分数 <= 11 算"认知受损"（Langa-Weir：痴呆 + CIND）


class FittedClassifier(FittedRegressor):
    """和东阳的 FittedRegressor 用同一套预处理，只是把机器换成"是/否"版本。"""

    def fit(self, data, y, sample_weight=None):
        z = self.design(data, fit=True)  # 东阳的预处理，原封不动
        if self.learner == 'elasticnet':
            # 东阳的 ElasticNet 用 alpha 控制惩罚强度；逻辑回归用 C。
            # 按 sklearn 文档的换算关系：C = 1 / (alpha × 样本数)
            alpha = self.params['alpha']
            self.model = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=self.params['l1_ratio'],
                                            C=1.0 / (alpha * len(z)), max_iter=5000, tol=1e-4,
                                            random_state=self.seed)
        elif self.learner == 'catboost':
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(loss_function='Logloss', random_seed=self.seed,
                                            thread_count=self.threads, verbose=False,
                                            allow_writing_files=False, **self.params)
        elif self.learner == 'lightgbm':
            from lightgbm import LGBMClassifier
            self.model = LGBMClassifier(objective='binary', random_state=self.seed,
                                        n_jobs=self.threads, verbosity=-1,
                                        deterministic=True, force_col_wise=True, **self.params)
        else:
            raise ValueError('Unknown learner: ' + self.learner)
        self.model.fit(z, np.asarray(y, dtype=int), sample_weight=sample_weight)
        return self

    def predict_proba(self, data):
        """返回每个人"受损"的概率。"""
        return self.model.predict_proba(self.design(data))[:, 1]


def settings(grid):
    """把试用清单展开成一种一种的组合（和东阳 workflow.py 里的写法一样）。"""
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def cross_validate(hrs, features, learner, params, config):
    """按家庭分组的 5 折交叉验证，返回每个人的"小测验"受损概率。"""
    prob = np.full(len(hrs), np.nan)
    for fold in sorted(hrs.cv_fold5.unique()):
        train = hrs.loc[hrs.cv_fold5.ne(fold)]
        mask = hrs.cv_fold5.eq(fold).to_numpy()
        test = hrs.loc[mask]
        # 同一家人不能同时出现在练习和小测验里
        assert not set(train.household_id) & set(test.household_id), 'Household leakage'
        model = FittedClassifier(learner, features, params, config['seed'], config['threads'])
        model.fit(train, train.y, pair_weights(train))
        prob[mask] = model.predict_proba(test)
    assert np.isfinite(prob).all(), 'Incomplete out-of-fold predictions'
    return prob


def best_f1_threshold(y, prob, w):
    """把每个人的概率（保留三位小数）轮流当阈值，找让 F1 最高的那个。"""
    candidates = np.unique(np.round(prob, 3))
    scores = [f1_score(y, prob >= t, sample_weight=w) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/cls/method1'))
    args = parser.parse_args()

    config = json.loads(Path(CONFIG).read_text())
    frames, spec = load_data(DATA)
    features = spec['features']['feature_sets'][config['source_feature_set']]  # 和东阳一样：共有的 29 个变量
    hrs = frames['HRS'].reset_index(drop=True)
    hrs['y'] = (hrs.outcome_cognition27 <= CUTOFF).astype(int)        # 第 1 步：贴标签
    w = pair_weights(hrs)                                             # 一人多对时，每人总权重相同

    # 第 2 步：试用清单里每种组合都做一次交叉验证，按 AUROC 挑最好的
    rows, best = [], None
    for learner, grid in config['endpoint_grids'].items():           # 东阳的试用清单，共 12 种
        for params in settings(grid):
            prob = cross_validate(hrs, features, learner, params, config)
            auroc = roc_auc_score(hrs.y, prob, sample_weight=w)
            auprc = average_precision_score(hrs.y, prob, sample_weight=w)
            rows.append({'learner': learner, 'params': json.dumps(params), 'AUROC': auroc, 'AUPRC': auprc})
            print(f'{learner} {params}  HRS 交叉验证 AUROC={auroc:.4f}  AUPRC={auprc:.4f}', flush=True)
            if best is None or auroc > best['AUROC']:
                best = {'learner': learner, 'params': params, 'AUROC': auroc, 'prob': prob}

    # 第 3 步：用胜出机器的交叉验证概率定阈值
    threshold = best_f1_threshold(hrs.y, best['prob'], w)
    print(f"\n胜出：{best['learner']} {best['params']}  AUROC={best['AUROC']:.4f}  F1 阈值={threshold}")

    # 第 4 步：用全部 HRS 重新训练胜出的机器，然后给 NLSY79 每个人算受损概率
    final = FittedClassifier(best['learner'], features, best['params'], config['seed'], config['threads'])
    final.fit(hrs, hrs.y, w)
    nlsy = frames['NLSY79']
    out = nlsy[['pair_id', 'person_id', 'household_id', 'cv_fold5', 'analysis_role']].copy()
    out['S_prob'] = final.predict_proba(nlsy)
    out['predicted_impaired'] = (out.S_prob >= threshold).astype(int)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / 'hrs_cv_results.csv', index=False)
    out.to_csv(args.out / 'nlsy_predictions.csv', index=False)
    (args.out / 'selection.json').write_text(json.dumps(
        {'winner': best['learner'], 'params': best['params'], 'hrs_cv_auroc': best['AUROC'],
         'threshold': threshold, 'cutoff': CUTOFF, 'features': features}, indent=2, ensure_ascii=False))
    print('结果已保存到', args.out)


if __name__ == '__main__':
    main()