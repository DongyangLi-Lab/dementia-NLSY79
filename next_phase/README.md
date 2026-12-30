# 下一阶段实验：连续认知预测与迁移改进

分支 `next-phase/continuous-and-adaptation`，基于 `NLSY79-experiment`。只新增文件，原有代码只被 `import`，没有改动。

| 文件 | 内容 |
|---|---|
| `continuous.py` | 第 1 点：随访总分与变化量预测（动态随访 4–16 年），与固定 8 年训练比较，NLSY79 内部加入 HRS 预测的增量 |
| `adaptation.py` | 第 4 点：重加权、领域自适应、校正，在 NLSY79 上比较 |
| `weighting.py` | 密度比、熵平衡、CORAL、交叉拟合校正 |
| `common.py` | 读数据、目标定义、设置挑选、成绩、按家庭 bootstrap |
| `../tests/test_next_phase.py` | 单元测试 |

## 运行

数据放在 `local_data/02_model_ready_cohort_pairs_v1.zip`（GitHub Releases，tag `DATA`）。在项目根目录：

```sh
python -m next_phase.continuous --rehearsal   # 彩排：打乱结局，只检查能否跑通
python -m next_phase.adaptation --rehearsal
python -m next_phase.continuous               # 正式运行
python -m next_phase.adaptation
PYTHONPATH=. python -m unittest discover -s tests
```

逐人预测写在 `runs/next_phase/`（git 忽略）；不含逐人记录的汇总放在 `experiments/next_phase/results/`。

## 评估纪律

- 默认只用 NLSY79 开发部分（1,845 人）。锁定测试集（460 人）要加 `--final`，定稿后只用一次。
- 重加权和领域自适应只用 NLSY79 开发部分的自变量，函数拿不到结局。只有 `*_recalibrated` 用结局（交叉拟合）。
- 事先定好的主比较：CatBoost、总分目标、`density_ratio_tempered` 对 `unweighted`、RMSE。其余为探索性分析，区间未做多重比较校正。
- 原仓库此前的分析已经看过全部 NLSY79 的结局，锁定测试集不是完全没被看过的数据。
