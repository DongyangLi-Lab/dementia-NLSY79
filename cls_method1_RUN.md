# 运行方法一（含 TabICL）

`cls_method1.py` 会在全部 HRS 数据上比较 14 种设置：ElasticNet、CatBoost、LightGBM 各 4 种，TabICL 2 种（n_estimators = 16 和 32）。另外还会跑一台只用基线认知和年龄的对照机器，它不参加比较。然后给 NLSY79 每个人算受损概率。

在 16GB 内存的 Mac 上，TabICL 会因为内存不够卡住，所以请在内存更大或有 GPU 的机器上跑。

## 1. 准备环境

复制一份现有的 Part 2 环境，再装 TabICL，不要动原来的环境：

```sh
conda create -n part2_tabicl --clone part2
conda activate part2_tabicl
pip install tabicl==0.1.3 -c requirements.txt
```

`-c requirements.txt` 会锁住已经固定的版本。模拟安装验证过：numpy、pandas、scikit-learn、catboost、lightgbm 的版本都不会变，只会新增 torch、tabicl 等包。

TabICL 第一次运行时，会从 Hugging Face 自动下载模型文件 `tabicl-classifier-v1.1-0506.ckpt`，和学姐论文用的是同一个版本。如果运行的机器不能上网，就先在能上网的机器上下载，再把 `~/.cache/huggingface/hub/models--jingang--TabICL-clf` 整个文件夹复制过去。

有 CUDA GPU 时，TabICL 会自动用 GPU；没有就用 CPU，会慢很多。

## 2. 运行

在项目根目录运行。数据要放在 `local_data/02_model_ready_cohort_pairs_v1.zip`：

```sh
python cls_method1.py
```

- 每一折跑完都会显示用时，可以据此估算还要多久。
- 顺序是：ElasticNet → CatBoost → LightGBM → TabICL → 对照机器。
- **中途断了**：重新运行同一条命令就行，已经跑完的设置会直接读存档。
- 请不要改任何设置。如果必须改，用 `--out` 换一个新文件夹，不要和旧存档混在一起。
- 如果 TabICL 还是内存不够，请把报错发回来，不要自己改设置。

## 3. 跑完后

把整个 `runs/cls/method1_v2/` 文件夹发回来，包括里面的 `progress/` 子文件夹。这个脚本只输出预测，不会读 NLSY79 的真实结局。
