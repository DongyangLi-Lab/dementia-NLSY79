"""两个实验共用的部分：读数据、定义目标、挑设置、算成绩、按家庭 bootstrap。

约定：所有预测最后都换算到"随访时 27 分总分"这个尺度上。
  - score  模型直接预测随访总分 Y
  - change 模型预测变化量 D = Y - 基线分数 B，再换回 B + D
同一个预测在两个尺度上的误差完全一样（RMSE、MAE 相同），只有 R2 和相关系数不同，
所以每张表都同时给 *_score 和 *_change 两套。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from part2_models.data import TARGET, load_data, pair_weights
from part2_models.estimators import FittedRegressor
from part2_models.workflow import settings

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'local_data/02_model_ready_cohort_pairs_v1.zip'
CONFIG = ROOT / 'planning/experiment_config.json'
BASELINE = 'baseline_cognition27'
TARGET_KINDS = ['score', 'change']
MAX_MISSING = 0.5
BANDS = ['4_to_under_8', '8_to_under_12', '12_to_16']


def load(final=False):
    """返回 HRS、NLSY79、特征清单、配置。

    默认只给 NLSY79 的开发部分。锁定测试集只在 final=True 时返回（方法定稿后用一次）。
    """
    config = json.loads(CONFIG.read_text())
    frames, spec = load_data(DATA)
    hrs = frames['HRS'].reset_index(drop=True)
    role = 'locked_test' if final else 'development'
    nlsy = frames['NLSY79'].loc[frames['NLSY79'].analysis_role.eq(role)].reset_index(drop=True)
    return hrs, nlsy, spec['features']['feature_sets'], config


def nlsy_development():
    """权重、领域自适应只允许看开发部分的自变量（跑 final 时也一样）。"""
    frames, _ = load_data(DATA)
    return frames['NLSY79'].loc[frames['NLSY79'].analysis_role.eq('development')].reset_index(drop=True)


def eight_year(frame):
    """结局调查年份 - 基线调查年份 = 8（和原来的固定 8 年样本定义相同）。"""
    return (frame.outcome_survey_year - frame.baseline_survey_year).eq(8).to_numpy()


def target_values(frame, kind):
    if kind == 'score':
        return frame[TARGET].to_numpy(dtype=float)
    if kind == 'change':
        return (frame[TARGET] - frame[BASELINE]).to_numpy(dtype=float)
    raise ValueError('Unknown target: ' + kind)


def to_score(prediction, frame, kind):
    return prediction + frame[BASELINE].to_numpy(dtype=float) if kind == 'change' else prediction


def fit_model(frame, features, learner, params, config, kind, weights=None):
    model = FittedRegressor(learner, features, params, config['seed'], config['threads'])
    return model.fit(frame, target_values(frame, kind), weights)


def predict_score(model, frame, kind):
    return to_score(model.predict(frame), frame, kind)


def cv_select(frame, features, learner, grid, config, kind, weights=None):
    """按家庭分组的交叉验证（用数据里的 cv_fold5），按加权 RMSE 挑设置。

    返回 (最好的设置, 它的 RMSE)。weights 同时用于训练和打分（重加权时即 importance-weighted CV）。
    """
    y = target_values(frame, kind)
    w = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
    best = None
    for params in settings(grid):
        prediction = np.full(len(frame), np.nan)
        for fold in sorted(frame.cv_fold5.unique()):
            mask = frame.cv_fold5.eq(fold).to_numpy()
            train = frame.loc[~mask]
            assert not set(train.household_id) & set(frame.loc[mask].household_id), 'Household leakage'
            model = fit_model(train, features, learner, params, config, kind,
                              None if weights is None else w[~mask])
            prediction[mask] = model.predict(frame.loc[mask])
        rmse = float(np.sqrt(np.average((prediction - y) ** 2, weights=w)))
        if best is None or rmse < best[1]:
            best = (params, rmse)
    return best


def drop_high_missing(train, features):
    rate = train[features].isna().mean()
    return [name for name in features if rate[name] <= MAX_MISSING]


def person_weights(frame):
    """每个人总权重相同（一人多对时平分），均值归一到 1。"""
    return pair_weights(frame)


def _r2(y, prediction):
    variance = np.var(y)
    return float(1 - np.mean((y - prediction) ** 2) / variance) if variance > 0 else np.nan


def _corr(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _slope(y, prediction):
    """校准斜率：y 对预测值回归的斜率，1 最好。"""
    variance = np.var(prediction)
    return float(np.cov(prediction, y, bias=True)[0, 1] / variance) if variance > 1e-12 else np.nan


def metrics(y_score, baseline, pred_score):
    change, pred_change = y_score - baseline, pred_score - baseline
    error = pred_score - y_score
    return {'RMSE': float(np.sqrt(np.mean(error ** 2))), 'MAE': float(np.mean(np.abs(error))),
            'bias': float(np.mean(error)),
            'R2_score': _r2(y_score, pred_score), 'r_score': _corr(y_score, pred_score),
            'slope_score': _slope(y_score, pred_score),
            'R2_change': _r2(change, pred_change), 'r_change': _corr(change, pred_change),
            'slope_change': _slope(change, pred_change)}


def bootstrap(frame, predictions, comparisons, repeats, seed):
    """按家庭有放回抽样。predictions: {名字: 总分尺度预测}；comparisons: [(参照, 新方法)]。

    返回两张表：每个模型的成绩 + 95% 区间；每组比较的差值（新方法减参照）+ 95% 区间。
    """
    y = frame[TARGET].to_numpy(dtype=float)
    baseline = frame[BASELINE].to_numpy(dtype=float)
    households = frame.household_id.to_numpy()
    groups = np.unique(households)
    members = [np.flatnonzero(households == g) for g in groups]
    rng = np.random.default_rng(seed)
    point = {name: metrics(y, baseline, p) for name, p in predictions.items()}
    draws = {name: [] for name in predictions}
    for _ in range(repeats):
        ids = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
        for name, p in predictions.items():
            draws[name].append(metrics(y[ids], baseline[ids], p[ids]))
    draws = {name: pd.DataFrame(rows) for name, rows in draws.items()}

    def interval(values):
        values = values.dropna()
        if values.empty:
            return [None, None]
        return [round(float(values.quantile(.025)), 4), round(float(values.quantile(.975)), 4)]

    def rounded(value):
        return None if not np.isfinite(value) else round(float(value), 4)

    models = [{'model': name, 'n': len(frame),
               **{k: {'estimate': rounded(v), 'ci95': interval(draws[name][k])} for k, v in point[name].items()}}
              for name in predictions]
    differences = [{'comparison': f'{new} - {ref}',
                    **{k: {'difference': rounded(point[new][k] - point[ref][k]),
                           'ci95': interval(draws[new][k] - draws[ref][k])}
                       for k in ['RMSE', 'MAE', 'R2_score', 'R2_change']}}
                   for ref, new in comparisons]
    return {'models': models, 'comparisons': differences}


def shuffle_outcomes(frame, seed=0):
    """彩排用：打乱结局，只检查脚本能不能跑通。"""
    frame = frame.copy()
    frame[TARGET] = np.random.default_rng(seed).permutation(frame[TARGET].to_numpy())
    return frame


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def table(rows, columns):
    """把 bootstrap 结果里的点估计打印成一张小表。"""
    return pd.DataFrame([{'model': r['model'], 'n': r['n'], **{c: r[c]['estimate'] for c in columns}}
                         for r in rows]).to_string(index=False)
