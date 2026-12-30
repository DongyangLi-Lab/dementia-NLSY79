"""方法一（是/否版本）：在 HRS 上训练"会不会认知受损"的模型，再给 NLSY79 每个人算受损概率。

运行方法（见 cls_method1_RUN.md）：
    python cls_method1.py            # part2 环境：东阳清单的 12 种设置 + 对照机器，TabICL 不上场
    python cls_method1.py --tabicl   # 装了 TabICL 的环境：接着上面的存档，只补跑 TabICL，再 14 种一起比

和东阳的版本保持一致的地方：
  - 数据预处理：直接借用东阳的 FittedRegressor.design()（补缺失值、统一尺度、分组变量处理）
  - 试用清单、随机种子、线程数：直接读东阳的 planning/experiment_config.json
  - 机器的固定设置：照抄东阳 estimators.py 里的写法
不同的地方（因为问题从"几分"变成了"是/否"）：
  - 机器换成对应的分类版本：ElasticNet -> 弹性网逻辑回归，CatBoostRegressor -> CatBoostClassifier，
    LGBMRegressor -> LGBMClassifier
  - 按学姐文档，候选里加上 TabICL（试用设置写在本文件里，不改东阳的配置文件）
  - 挑机器看 AUROC（学姐文档的要求），不看 RMSE
  - 阈值按 HRS 交叉验证里 F1 最高来定（学姐文档的要求）
  - 另加一台"对照机器"：只用基线认知和年龄（学姐文档的要求），只当参照，不参加挑选

每试完一种设置就把结果存进 <out>/progress/，中途断了重新运行同一条命令就会接着跑。
这个脚本不会看 NLSY79 的真实结局，只输出预测。对答案留到最后一步。

时间区间：只用 8 年那一组（结局调查年份 - 基线调查年份 = 8），HRS 10,665 对，NLSY79 1,117 人。
之前 4-16 年版本的结果在 runs/cls/，不会被覆盖。
"""
import argparse
import importlib.metadata
import itertools
import json
import time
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
MAX_MISSING = 0.5  # 训练数据里缺失超过这个比例的变量不用（学姐 12 月 3 日邮件：NLSY79 独有变量去掉 16 个）
HORIZON = 8  # 东阳 11 月 24 日的决定：只用结局调查年份 - 基线调查年份 = 8 的记录

# TabICL 的试用清单：n_estimators 照学姐论文试 16 和 32。
# batch_size 只影响内存和速度、不影响结果（实测 8 和 16 的预测完全相同），所以固定为 8。
TABICL_GRID = {'n_estimators': [16, 32], 'batch_size': [8]}
TABICL_CHECKPOINT = 'tabicl-classifier-v1.1-0506.ckpt'  # 和学姐论文用的同一个版本
OUTPUTS = ['hrs_cv_results.csv', 'nlsy_predictions.csv', 'selection.json']  # 跑完后保存的三个结果文件
PREDICT_CHUNK = 1000  # 每次只猜 1000 人，省内存（实测分批猜和一次猜完结果完全相同）

# 对照机器只看这两项（学姐文档："只用基线认知和年龄的简单模型"）
REFERENCE_FEATURES = ['baseline_cognition27', 'age_years']


class FittedClassifier(FittedRegressor):
    """和东阳的 FittedRegressor 用同一套预处理，只是把机器换成"是/否"版本。"""

    def fit(self, data, y, sample_weight=None):
        z = self.design(data, fit=True)  # 东阳的预处理，原封不动
        y = np.asarray(y, dtype=int)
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
        elif self.learner == 'tabicl':
            from tabicl import TabICLClassifier
            self.model = TabICLClassifier(random_state=self.seed, checkpoint_version=TABICL_CHECKPOINT,
                                          **self.params)
            # TabICL 的 fit 不接受权重：一人多对时，每一对都按一份算
            self.model.fit(z, y)
            return self
        elif self.learner == 'reference':
            # 对照机器：最普通的逻辑回归，不加惩罚
            self.model = LogisticRegression(penalty=None, max_iter=1000)
        else:
            raise ValueError('Unknown learner: ' + self.learner)
        self.model.fit(z, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, data):
        """返回每个人"受损"的概率。分批猜，省内存。"""
        z = self.design(data)
        return np.concatenate([self.model.predict_proba(z[i:i + PREDICT_CHUNK])[:, 1]
                               for i in range(0, len(z), PREDICT_CHUNK)])


def fixed_horizon(frame):
    """只留下 8 年那一组。按调查年份相减算，所以实际间隔（followup_years）大约在 6.6 到 9 年多之间。"""
    keep = (frame.outcome_survey_year - frame.baseline_survey_year).eq(HORIZON)
    return frame.loc[keep].reset_index(drop=True)


def drop_high_missing(train, features):
    """只看训练数据：缺失比例超过 MAX_MISSING 的变量去掉。返回留下的变量，和去掉的变量及其缺失比例。"""
    rate = train[features].isna().mean()
    dropped = {name: round(float(rate[name]), 4) for name in features if rate[name] > MAX_MISSING}
    return [name for name in features if name not in dropped], dropped


def settings(grid):
    """把试用清单展开成一种一种的组合（和东阳 workflow.py 里的写法一样）。"""
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def cross_validate(hrs, features, learner, params, config):
    """按家庭分组的 5 折交叉验证，返回每个人的"小测验"受损概率。"""
    prob = np.full(len(hrs), np.nan)
    for fold in sorted(hrs.cv_fold5.unique()):
        started = time.monotonic()
        train = hrs.loc[hrs.cv_fold5.ne(fold)]
        mask = hrs.cv_fold5.eq(fold).to_numpy()
        test = hrs.loc[mask]
        # 同一家人不能同时出现在练习和小测验里
        assert not set(train.household_id) & set(test.household_id), 'Household leakage'
        model = FittedClassifier(learner, features, params, config['seed'], config['threads'])
        model.fit(train, train.y, pair_weights(train))
        prob[mask] = model.predict_proba(test)
        print(f'    第 {fold} 折完成，用时 {time.monotonic() - started:.0f} 秒', flush=True)
    assert np.isfinite(prob).all(), 'Incomplete out-of-fold predictions'
    return prob


def cross_validate_saved(hrs, features, learner, params, config, progress):
    """和 cross_validate 一样，但结果存进 progress 文件夹；已经存过的直接读出来，不重跑。"""
    name = learner + ''.join(f'__{k}-{v}' for k, v in params.items()) + '.csv.gz'
    path = progress / name
    if path.exists():
        saved = pd.read_csv(path)
        assert saved.pair_id.tolist() == hrs.pair_id.tolist(), 'Saved progress does not match the data: ' + name
        print(f'{learner} {params}  已经跑过，读取存档', flush=True)
        return saved.prob.to_numpy()
    print(f'{learner} {params}  开始交叉验证', flush=True)
    prob = cross_validate(hrs, features, learner, params, config)
    pending = path.with_name('pending_' + name)  # 先写临时文件再改名，避免中途断掉留下半个文件
    pd.DataFrame({'pair_id': hrs.pair_id, 'prob': prob}).to_csv(pending, index=False)
    pending.rename(path)
    return prob


def best_f1_threshold(y, prob, w):
    """把每个人的概率（保留三位小数）轮流当阈值，找让 F1 最高的那个。"""
    candidates = np.unique(np.round(prob, 3))
    scores = [f1_score(y, prob >= t, sample_weight=w) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def versions():
    """记下关键软件的版本，方便以后复现。"""
    result = {}
    for name in ['numpy', 'pandas', 'scikit-learn', 'catboost', 'lightgbm', 'tabicl', 'torch']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/cls8/method1'))
    parser.add_argument('--tabicl', action='store_true', help='让 TabICL 也参加比较（需要装了 TabICL 的环境）')
    args = parser.parse_args()
    done = args.out / 'selection.json'
    if done.exists():
        if args.tabicl and not json.loads(done.read_text())['tabicl_included']:
            # 之前跑的是不含 TabICL 的版本：把那份结果挪到子文件夹留底，然后接着跑 TabICL
            keep = args.out / 'without_tabicl'
            keep.mkdir()
            for name in OUTPUTS:
                (args.out / name).rename(keep / name)
            print(f'不含 TabICL 的旧结果已挪到 {keep}，现在接着跑 TabICL\n', flush=True)
        else:
            raise SystemExit(f'{args.out} 已经跑完了。要重跑请换一个 --out 文件夹，旧结果不覆盖。')

    config = json.loads(Path(CONFIG).read_text())
    frames, spec = load_data(DATA)
    features = spec['features']['feature_sets'][config['source_feature_set']]  # 和东阳一样：共有的 29 个变量
    hrs = fixed_horizon(frames['HRS'])
    hrs['y'] = (hrs.outcome_cognition27 <= CUTOFF).astype(int)        # 第 1 步：贴标签
    features, dropped = drop_high_missing(hrs, features)              # 共有变量缺失都很少，一个也不会去掉
    print(f'用 {len(features)} 个变量，因缺失太多去掉 {len(dropped)} 个', flush=True)
    w = pair_weights(hrs)                                             # 一人多对时，每人总权重相同

    # 存档前先记下这次的设定；接着跑时设定必须一样，否则存档不能混用
    grids = dict(config['endpoint_grids'], tabicl=TABICL_GRID)       # 东阳的 12 种 + TabICL 2 种
    plan = {'cutoff': CUTOFF, 'horizon_years': HORIZON, 'features': features, 'grids': grids, 'reference_features': REFERENCE_FEATURES,
            'seed': config['seed'], 'threads': config['threads'], 'tabicl_checkpoint': TABICL_CHECKPOINT}
    progress = args.out / 'progress'
    progress.mkdir(parents=True, exist_ok=True)
    plan_path = progress / 'plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, '存档的设定和现在不一样，请换一个 --out 文件夹'
    else:
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False))

    # 第 2 步：试用清单里每种组合都做一次交叉验证，按 AUROC 挑最好的
    rows, best = [], None
    for learner, grid in grids.items():
        if learner == 'tabicl' and not args.tabicl:
            print('TabICL 这次不上场（没有加 --tabicl）', flush=True)
            continue
        for params in settings(grid):
            prob = cross_validate_saved(hrs, features, learner, params, config, progress)
            auroc = roc_auc_score(hrs.y, prob, sample_weight=w)
            auprc = average_precision_score(hrs.y, prob, sample_weight=w)
            rows.append({'role': 'candidate', 'learner': learner, 'params': json.dumps(params),
                         'AUROC': auroc, 'AUPRC': auprc})
            print(f'{learner} {params}  HRS 交叉验证 AUROC={auroc:.4f}  AUPRC={auprc:.4f}', flush=True)
            if best is None or auroc > best['AUROC']:
                best = {'learner': learner, 'params': params, 'AUROC': auroc, 'prob': prob}

    # 对照机器：同样的交叉验证，但不参加挑选
    ref_prob = cross_validate_saved(hrs, REFERENCE_FEATURES, 'reference', {}, config, progress)
    ref_auroc = roc_auc_score(hrs.y, ref_prob, sample_weight=w)
    rows.append({'role': 'reference', 'learner': 'reference', 'params': json.dumps({}), 'AUROC': ref_auroc,
                 'AUPRC': average_precision_score(hrs.y, ref_prob, sample_weight=w)})
    print(f'对照机器（只用基线认知和年龄）  HRS 交叉验证 AUROC={ref_auroc:.4f}', flush=True)

    # 第 3 步：用交叉验证概率定阈值（胜出机器和对照机器各定各的）
    threshold = best_f1_threshold(hrs.y, best['prob'], w)
    ref_threshold = best_f1_threshold(hrs.y, ref_prob, w)
    print(f"\n胜出：{best['learner']} {best['params']}  AUROC={best['AUROC']:.4f}  F1 阈值={threshold}")
    print(f'对照机器 F1 阈值={ref_threshold}')

    # 第 4 步：用全部 HRS 重新训练，然后给 NLSY79 每个人算受损概率
    print('\n用全部 HRS 重新训练，给 NLSY79 每个人算概率……', flush=True)
    final = FittedClassifier(best['learner'], features, best['params'], config['seed'], config['threads'])
    final.fit(hrs, hrs.y, w)
    reference = FittedClassifier('reference', REFERENCE_FEATURES, {}, config['seed'], config['threads'])
    reference.fit(hrs, hrs.y, w)
    nlsy = fixed_horizon(frames['NLSY79'])
    out = nlsy[['pair_id', 'person_id', 'household_id', 'cv_fold5', 'analysis_role']].copy()
    out['S_prob'] = final.predict_proba(nlsy)
    out['predicted_impaired'] = (out.S_prob >= threshold).astype(int)
    out['reference_prob'] = reference.predict_proba(nlsy)
    out['reference_impaired'] = (out.reference_prob >= ref_threshold).astype(int)

    pd.DataFrame(rows).to_csv(args.out / 'hrs_cv_results.csv', index=False)
    out.to_csv(args.out / 'nlsy_predictions.csv', index=False)
    # selection.json 最后写：它存在就说明整个流程跑完了
    (args.out / 'selection.json').write_text(json.dumps(
        {'winner': best['learner'], 'params': best['params'], 'hrs_cv_auroc': best['AUROC'],
         'threshold': threshold, 'cutoff': CUTOFF, 'horizon_years': HORIZON, 'tabicl_included': args.tabicl,
         'n_hrs_pairs': len(hrs), 'n_nlsy': len(nlsy),
         'max_missing': MAX_MISSING, 'dropped_features': dropped, 'features': features,
         'reference': {'features': REFERENCE_FEATURES, 'hrs_cv_auroc': ref_auroc, 'threshold': ref_threshold},
         'tabicl_checkpoint': TABICL_CHECKPOINT, 'versions': versions()}, indent=2, ensure_ascii=False))
    print('结果已保存到', args.out)
    if not args.tabicl:
        print('注意：这份结果不含 TabICL，胜出的只是东阳清单 12 种设置里最好的。')


if __name__ == '__main__':
    main()
