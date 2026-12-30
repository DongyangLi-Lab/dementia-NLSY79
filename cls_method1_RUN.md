# 运行方法一（8 年版本）

`cls_method1.py` 只用 8 年那一组记录（结局调查年份 − 基线调查年份 = 8）：HRS 10,665 对，NLSY79 1,117 人。

它在 HRS 上比较 14 种设置：ElasticNet、CatBoost、LightGBM 各 4 种（东阳的清单），TabICL 2 种（n_estimators = 16 和 32）。另外还会跑一台只用基线认知和年龄的对照机器，它不参加比较。然后给 NLSY79 每个人算受损概率。

分两步跑，两步用同一个结果文件夹 `runs/cls8/method1/`：

| 步骤 | 谁跑 | 命令 | 跑什么 |
|---|---|---|---|
| 第 1 步 | Lilac（`part2` 环境） | `python cls_method1.py` | 前 12 种 + 对照机器 |
| 第 2 步 | 东阳（装了 TabICL 的环境） | `python cls_method1.py --tabicl` | 读第 1 步的存档，只补跑 TabICL 2 种，再 14 种一起比 |

第 1 步的结果不含 TabICL，胜出的只是 12 种里最好的。第 2 步开始时，会把第 1 步的三个结果文件挪到 `runs/cls8/method1/without_tabicl/` 留底，再写入 14 种一起比的结果。

## 第 2 步的准备（东阳）

1. 拿到 Lilac 发来的整个 `runs/cls8/method1/` 文件夹（包括 `progress/` 子文件夹），放在项目里同样的位置。
2. 复制一份现有的 Part 2 环境，再装 TabICL，不要动原来的环境：

```sh
conda create -n part2_tabicl --clone part2
conda activate part2_tabicl
pip install tabicl==0.1.3 -c requirements.txt
```

`-c requirements.txt` 会锁住已经固定的版本。模拟安装验证过：numpy、pandas、scikit-learn、catboost、lightgbm 的版本都不会变，只会新增 torch、tabicl 等包。

TabICL 第一次运行时，会从 Hugging Face 自动下载模型文件 `tabicl-classifier-v1.1-0506.ckpt`，和学姐论文用的是同一个版本。如果运行的机器不能上网，就先在能上网的机器上下载，再把 `~/.cache/huggingface/hub/models--jingang--TabICL-clf` 整个文件夹复制过去。

有 CUDA GPU 时，TabICL 会自动用 GPU；没有就用 CPU，会慢很多。

## 运行时

在项目根目录运行。数据要放在 `local_data/02_model_ready_cohort_pairs_v1.zip`。

- 每一折跑完都会显示用时，可以据此估算还要多久。
- 顺序是：ElasticNet → CatBoost → LightGBM → TabICL → 对照机器。
- **中途断了**：重新运行同一条命令就行，已经跑完的设置会直接读存档。
- 请不要改任何设置。如果必须改，用 `--out` 换一个新文件夹，不要和旧存档混在一起。
- 如果 TabICL 内存不够，请把报错发回来，不要自己改设置。

## 跑完后

把整个 `runs/cls8/method1/` 文件夹发回来，包括里面的 `progress/` 和 `without_tabicl/` 子文件夹。这个脚本只输出预测，不会读 NLSY79 的真实结局。
