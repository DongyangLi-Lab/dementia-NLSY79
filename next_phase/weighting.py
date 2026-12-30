"""样本重加权和领域自适应的计算。这里的函数只接收自变量，拿不到 NLSY79 的结局。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

BINARY = {'female', 'employed', 'smoke_ever100', 'smoke_now', 'health_limits_work', 'baseline_telephone'}


def continuous_columns(features):
    return [f for f in features if '__' not in f and f not in BINARY]


def matrices(source, target, features):
    """用 HRS（source）的中位数补缺失、用 HRS 的均值和标准差做标准化。"""
    a, b = source[features].astype(float), target[features].astype(float)
    median = a.median()
    a, b = a.fillna(median), b.fillna(median)
    mean, sd = a.mean(), a.std(ddof=0).replace(0, 1)
    return ((a - mean) / sd).to_numpy(), ((b - mean) / sd).to_numpy()


def normalize(weights):
    weights = np.asarray(weights, dtype=float)
    return weights / weights.mean()


def effective_sample_size(weights):
    return float(np.sum(weights) ** 2 / np.sum(np.square(weights)))


def density_ratio(source, target, features, base, power=1.0, clip_quantile=0.99, seed=42):
    """领域分类器（HRS=0, NLSY79=1）给出的几率 = 密度比。

    power < 1 时做"温和化"（w ** power），并在 clip_quantile 处截断极端权重。
    base 是每个 HRS 配对的个人权重；返回值 = base * 重要性权重，均值归一到 1。
    """
    a, b = matrices(source, target, features)
    x = np.vstack([a, b])
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    prior = np.r_[base * len(a) / np.sum(base), np.full(len(b), len(a) / len(b))]
    model = LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit(x, d, sample_weight=prior)
    log_odds = model.decision_function(a)
    ratio = np.exp(power * np.clip(log_odds, -30, 30))
    ratio = np.minimum(ratio, np.quantile(ratio, clip_quantile))
    return normalize(base * ratio)


def domain_auc(source, target, features, base, seed=42):
    """两个调查有多容易区分（0.5 = 分不出来，1 = 完全分得开）。按家庭分组交叉验证。"""
    a, b = matrices(source, target, features)
    x = np.vstack([a, b])
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    groups = np.r_[source.household_id.astype(str).radd('H').to_numpy(),
                   target.household_id.astype(str).radd('N').to_numpy()]
    weight = np.r_[base * len(a) / np.sum(base), np.full(len(b), len(a) / len(b))]
    score = np.zeros(len(d))
    for train, test in GroupKFold(n_splits=5).split(x, d, groups):
        model = LogisticRegression(C=1.0, max_iter=5000, random_state=seed)
        score[test] = model.fit(x[train], d[train], sample_weight=weight[train]).decision_function(x[test])
    return float(roc_auc_score(d, score, sample_weight=weight))


def entropy_balance(source, target, features, base, ridge=1e-4):
    """熵平衡：找一组最接近原权重的权重，让 HRS 各变量的加权均值等于 NLSY79 的均值。"""
    a, b = matrices(source, target, features)
    goal = b.mean(axis=0)
    log_base = np.log(base / np.sum(base))
    centered = a - goal

    def objective(lam):
        z = log_base + centered @ lam
        total = logsumexp(z)
        w = np.exp(z - total)
        return total + 0.5 * ridge * lam @ lam, centered.T @ w + ridge * lam

    result = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 5000, 'gtol': 1e-8})
    z = log_base + centered @ result.x
    return normalize(np.exp(z - logsumexp(z)))


def balance(source, target, features, weights):
    """每个变量的标准化均值差 |HRS 加权均值 - NLSY79 均值| / 合并标准差（未加权）。"""
    a, b = matrices(source, target, features)
    pooled = np.sqrt((a.var(axis=0) + b.var(axis=0)) / 2)
    pooled[pooled == 0] = 1
    smd = np.abs(np.average(a, axis=0, weights=weights) - b.mean(axis=0)) / pooled
    return pd.Series(smd, index=features)


def coral(source, target, features, weights, ridge=1e-6):
    """CORAL：把 HRS 连续变量的均值和协方差对齐到 NLSY79。返回改过的 HRS 副本，缺失仍为缺失。"""
    columns = continuous_columns(features)
    a, b = source[columns].astype(float), target[columns].astype(float)
    missing = a.isna()
    median = a.median()
    a, b = a.fillna(median).to_numpy(), b.fillna(median).to_numpy()
    w = weights / np.sum(weights)
    mean_a, mean_b = w @ a, b.mean(axis=0)
    cov_a = (a - mean_a).T @ ((a - mean_a) * w[:, None])
    cov_b = np.cov(b, rowvar=False, bias=True)
    scale = np.sqrt(np.diag(cov_a))
    scale[scale == 0] = 1

    def power(matrix, p):
        values, vectors = np.linalg.eigh(matrix)
        return (vectors * np.maximum(values, ridge) ** p) @ vectors.T

    # 在按 HRS 标准差缩放后的尺度上做，避免量纲差异
    ra = cov_a / np.outer(scale, scale)
    rb = cov_b / np.outer(scale, scale)
    moved = ((a - mean_a) / scale) @ power(ra, -0.5) @ power(rb, 0.5) * scale + mean_b
    out = source.copy()
    out[columns] = pd.DataFrame(moved, columns=columns, index=source.index).mask(missing)
    return out


def recalibrate(y, prediction, households, seed=42, folds=5):
    """有监督的领域自适应：用一部分 NLSY79 的结局拟合 y = a + b * 预测，应用到其余的人。

    按家庭分组交叉拟合，每个人的校正系数都不是用自己拟合的。
    """
    y, prediction, households = map(np.asarray, (y, prediction, households))
    order = np.random.default_rng(seed).permutation(len(y))
    out = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=folds).split(order, groups=households[order]):
        train, test = order[train], order[test]
        slope, intercept = np.polyfit(prediction[train], y[train], 1)
        out[test] = intercept + slope * prediction[test]
    return out
