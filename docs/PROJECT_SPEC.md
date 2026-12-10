# 题目一「分类器评价的不确定性」工程规范（团队共享契约）

> 任务来源：`D:\统计学硕\研0统计强化\作业\大数据期末论文题目.pdf` 题目一，实验方案严格遵循
> `D:\统计学硕\研0统计强化\作业\大数据实验.md`。
> 本文件是**唯一接口契约**：路径、字段、命名、随机性、统计口径都以此为准。需要变更时先通知 Lead。

## 0 环境与项目根

- Python（必须用）：`C:\Users\聂林波\AppData\Local\Programs\Python\Python314\python.exe`
  - 已装：torch 2.14.0（CPU）、torchvision 0.29、scikit-learn 1.8.0、numpy 2.4.6、pandas 3.0.3、
    scipy 1.17.1、matplotlib 3.10.9、xlrd 2.0.2、tqdm 4.67.3。
  - **未装**：yaml、seaborn。不要 pip install；配置用 JSON。
- 计算：**仅 CPU**（`torch.set_num_threads(6)`），不占用 GPU；单次训练 ≤ 10 分钟。
- LaTeX：`xelatex` / `latexmk` 在 PATH（TeX Live 2026）。
- 项目根：`D:\统计学硕\研0统计强化\作业\topic1-classifier-uncertainty`
- 运行约定：**所有脚本从项目根运行**（`python src/xxx.py`）；代码内用
  `ROOT = pathlib.Path(__file__).resolve().parents[1]`，不要硬编码盘符；文件读写 `encoding="utf-8"`。
- 图片内所有文字用英文（matplotlib 不保证中文字体），图注/正文中文写在论文里。统一风格：
  `matplotlib.use("Agg")`、`dpi=300`、`bbox_inches="tight"`、字号 9–11、网格 alpha=0.3。

## 1 数据、划分与预处理

### 1.1 原始数据（已由 Lead 下载到 `data/raw/`）
| 数据集 | 文件 | 说明 |
|---|---|---|
| FashionMNIST | `data/raw/fashion-mnist/train-images-idx3-ubyte.gz` 等 4 个 IDX 文件 | 官方镜像 `http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/`；Zalando Research，MIT License；引用 Xiao et al. 2017 |
| UCI 信用违约 | `data/raw/uci/default_of_credit_card_clients.xls` | UCI ML Repository ID 350；CC BY 4.0；引用 Yeh & Lien 2009；30,000 行 × 25 列（含 ID 与表头行） |

- FashionMNIST：60,000 训练 + 10,000 测试，28×28 灰度，按行优先展平为 784 维；10 类，
  类别名固定（顺序 0..9）：`T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot`。
- UCI：第 1 列 `ID` 丢弃；特征 23 个：`LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0..PAY_6,
  BILL_AMT1..6, PAY_AMT1..6`；标签 `default payment next month`（1=违约，正类约 22%）。
- `data/README_DATA.md`（data-eng 写）：来源 URL、许可、引用、文件大小与 SHA-256、下载/转换命令。

### 1.2 数据划分（**先保存再训练**，固定 `SPLIT_SEED = 2025`）
- **FashionMNIST**：对官方训练集 60,000 条做 `np.random.RandomState(2025).permutation(60000)`：
  `train = perm[:50000]`、`val = perm[50000:]`（都是官方训练集内的下标）；`test = 官方测试集 0..9999`（原顺序）。
- **UCI**：30,000 条，按标签分层：每类内部 `RandomState(2025)` 置换，
  `n_train=round(0.7*n_c)`、`n_val=round(0.1*n_c)`、其余为 test（合计约 21000/3000/6000，实际值以脚本为准）。
- 产物 `results/splits/splits.json`：
  ```json
  {"fashion_mnist": {"seed": 2025, "n_total": 60000, "n_test_total": 10000,
     "train_idx": [0], "val_idx": [0], "test_idx": [0],
     "class_counts_train": {"0": 0}, "class_counts_test": {"0": 0},
     "sha256": "hex", "sha256_inputs": "hex"},
   "uci": {"...": "同上，n_total=30000"}}
  ```
  下标含义：FashionMNIST 的 train/val 是**官方训练集内**下标、test 是**官方测试集内**下标；UCI 全部是
  `data/processed/uci_cache.csv` 的行号（0..29999，缓存行顺序 = 原始 xls 数据行顺序）。
  `sha256` 计算方式：`sha256(train_idx.tobytes() + val_idx.tobytes() + test_idx.tobytes() + str(seed).encode())`。
- 另写 `results/splits/splits_sha256.txt`：两行 `dataset<TAB>sha256`，供论文引用。
- 自检（`src/data.py` 内断言）：三集合两两无交集；并集=全集；分层比例误差 ≤1；
  保存与读取的 idx 完全一致；写出后重新读取校验哈希。

### 1.3 预处理（**只在训练集上拟合**）
- FashionMNIST：`float32 / 255.0`，再按**训练集**全局均值/标准差标准化（单标量）。参数写入
  `results/splits/preprocess.json`：`{"fashion_mnist": {"mean": 0.0, "std": 1.0}}`。
- UCI：
  - one-hot：`SEX, EDUCATION, MARRIAGE`。类别集合**仅由训练集**确定（升序），未知类别→全 0 行；
  - 数值标准化：`LIMIT_BAL, AGE, PAY_0..PAY_6, BILL_AMT1..6, PAY_AMT1..6`（PAY_x 作为有序数值），
    `(x-mean_train)/std_train`（std=0 时置 1）；
  - 参数写入 `results/splits/preprocess.json` 的 `uci` 字段（类别列表、均值、标准差、最终特征维数）。
- 缓存：`data/processed/fashion_mnist_cache.npz`（`x_train uint8 60000×784, y_train uint8, x_test uint8 10000×784, y_test uint8`）；
  `data/processed/uci_cache.csv`（30000 行 = 23 特征 + `default` 标签，列顺序固定，无 ID、无表头行冗余）。

### 1.4 `src/data.py`（data-eng）
函数（供 train.py 与其它脚本 import）：
```python
load_fashion_mnist(root) -> dict  # {'x_train','y_train','x_test','y_test'} uint8，走缓存
load_uci(root) -> pd.DataFrame    # 走缓存 CSV，列名固定
get_splits(root) -> dict          # 读 results/splits/splits.json；不存在则报错提示先 --prepare
build_splits(root) -> dict        # 生成并保存 splits（幂等）
preprocess_dataset(dataset, x_train_raw, x_val_raw, x_test_raw, splits, root) -> (x_tr, x_val, x_te, params)
prepare_all(root) -> None         # 首次运行：下载校验→缓存→划分→预处理参数→写 README_DATA 校验位
```
CLI：`python src/data.py --prepare`（一次跑通，幂等：重复运行产物逐字节一致；如已存在则跳过并校验哈希）。
额外自检入口：`python src/data.py --selfcheck` 打印交集、大小、哈希、类别分布。

## 2 模型与训练（model-eng：`src/models.py`、`src/train.py`）

### 2.1 模型（PyTorch，从头训练，CPU）
```python
build_model(name: str, in_dim: int, n_classes: int) -> nn.Module
```
| name | FashionMNIST (C=10) | UCI (C=2，sigmoid) |
|---|---|---|
| `logreg` | `Linear(784, 10)` | `Linear(d, 1)` + sigmoid |
| `mlp` | `Linear(784,256) → ReLU → Linear(256,10)` | `Linear(d,64) → ReLU → Linear(64,32) → ReLU → Linear(32,1)` + sigmoid |

- FashionMNIST 损失 `nn.CrossEntropyLoss`，UCI 损失 `nn.BCEWithLogitsLoss`。
- 模型 forward 返回 **logits**（FashionMNIST C 维；UCI 1 维），概率在训练脚本内计算。

### 2.2 训练协议（预注册，禁止看测试集调参）
- 优化器 Adam，`batch_size=256`；`max_epochs`：FashionMNIST `logreg=25, mlp=30`；UCI `logreg=100, mlp=150`。
- 早停：监控**验证集损失**，`patience=5`、`min_epochs=3`，恢复验证损失最优的 epoch 权重；记录 `best_epoch`。
- 超参选择（一次性，写死）：`lr ∈ {1e-3, 3e-3}`、`weight_decay ∈ {0, 1e-4}` 共 4 组，
  仅用 **seed=0 + 验证集损失** 选择；选择规则：验证损失最低者，若并列取 `lr` 较小、再并列取 `weight_decay` 较小。
  结果写入 `configs/selected_hyperparams.json`（结构见 2.4），**5 个种子复用**，此后不再更改。
- 确定性：`random.seed / np.random.seed / torch.manual_seed(seed)`；`torch.use_deterministic_algorithms(True)`；
  `torch.set_num_threads(6)`；DataLoader `num_workers=0`、`shuffle=True` 用 `torch.Generator(seed)`；
  同一命令重复运行必须**逐位一致**（指标与预测）。
- 训练时间：`train_time_sec` 只统计训练+验证循环（`time.perf_counter`）；`total_time_sec` 为整进程内的训练段总耗时。

### 2.3 CLI 与产物（严格按此命名）
```bash
python src/train.py --dataset fashion_mnist --model logreg --seed 0
python src/train.py --select-hparams            # 选超参，生成 configs/selected_hyperparams.json
python src/train.py --run-all                   # 20 次正式训练（2 数据集 × 2 模型 × 5 种子），已存在产物则跳过
```
- 文件名统一：`{dataset}__{model}__seed{seed}`，其中 `dataset ∈ {fashion_mnist, uci}`、`model ∈ {logreg, mlp}`、`seed ∈ {0,1,2,3,4}`。
- `results/predictions/{stem}.npz`：
  - `y_true` int64 [N]、`y_pred` int64 [N]、`prob` float32 [N, C]（UCI 必须保存两列 `[p0, p1]`）、
    `test_idx` int64 [N]（= splits 中该数据集 test_idx 数组，**顺序完全一致**）、`classes`（Unicode 数组，FashionMNIST 10 个类名，UCI `["No Default","Default"]`）。
- `results/metrics/{stem}.json`：
  ```json
  {"dataset": "...", "model": "...", "seed": 0, "n_params": 0,
   "config": {"arch": {"hidden": [256]}, "lr": 0.001, "weight_decay": 0.0, "batch_size": 256,
              "max_epochs": 30, "patience": 5, "min_epochs": 3, "optimizer": "adam"},
   "split_sha256": "hex", "n_test": 10000,
   "val": {"acc": 0.0, "loss": 0.0, "best_epoch": 0, "epochs_run": 0},
   "metrics": {"accuracy": 0.0, "macro_f1": 0.0, "macro_auc": 0.0, "macro_ap": 0.0, "kappa": 0.0},
   "per_class": {"<class name>": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}},
   "confusion": [[0]],
   "train_time_sec": 0.0, "total_time_sec": 0.0,
   "env": {"torch": "...", "numpy": "...", "python": "3.14", "device": "cpu"}}
  ```
- `results/logs/{stem}.log`：逐 epoch 的 train/val loss 与 acc。
- 指标计算必须复用 `metrics_and_intervals.py` 的 `metrics_all()`（stats-eng 提供），不要自己另写一套。

## 3 统计方法（stats-eng：`src/metrics_and_intervals.py`、`src/paired_tests.py`、`tests/`）

### 3.1 指标定义（越大越好）
- `accuracy = mean(y_pred == y_true)`
- `macro_f1 = sklearn f1_score(average="macro", zero_division=0)`
- `macro_auc`：对每个类 c 做 one-vs-rest 二分类 AUC（`roc_auc_score(c==y, prob[:,c])`），再对类取算术平均。
  UCI 即正类 AUC。若某类在样本中只有单一类别（bootstrap 中可能出现）→ 跳过该类并对其余类平均
  （若全部跳过则该 replicate 记 NaN，CI 计算时丢弃 NaN 并记录被丢弃数量）。
- `macro_ap`：对每个类 c 做 `average_precision_score(c==y, prob[:,c])`，再算术平均（UCI 即正类 AP）。
  **全文统一 AP=平均精度，不使用梯形 PR-AUC。**
- `kappa = cohen_kappa_score`.
- `metrics_all(y_true, prob, classes) -> dict` 返回上述 5 个指标 + `per_class` + `confusion`。

### 3.2 置信区间
- 准确率：**Wilson 区间**（无连续性校正），`z = 1.959963984540054`：
  `center=(p+z²/2n)/(1+z²/n)`，`half=z*sqrt(p(1-p)/n+z²/(4n²))/(1+z²/n)`，截断到 [0,1]。
  `wilson_interval(k, n) -> (lo, hi)`。
- 其余指标：**分层 Bootstrap 百分位区间**：按真实类别分层，各类内有放回抽 n_c 个，
  `B=5000`（主结果），百分位 `[2.5, 97.5]`；不称 BCa。
- 固定随机数：`rng_seed = int.from_bytes(sha256(f"{SEED_BOOT}|{dataset}|{model}|{metric}|{seed}").digest()[:4],"big")`，
  `SEED_BOOT = 20250101`（常量写进 `src/paired_tests.py` 或 `metrics_and_intervals.py` 顶部）。
  **禁止使用 Python `hash()`**（哈希随机化）。
- 接口：
  ```python
  stratified_bootstrap_metric(y_true, prob, classes, metric_name, B, seed) -> np.ndarray  # B 个 replicate 值
  bootstrap_ci(y_true, prob, classes, metric_name, B, seed) -> (lo, hi, values)
  paired_bootstrap_delta(y_true, prob_a, prob_b, classes, metric_name, B, seed)
      -> {"delta": float, "ci": (lo, hi), "p": float, "n_valid": int}
  ```
  配对版本**必须对两个模型使用完全相同的重采样索引**（同一 replicate 的 idx 同时用于 A、B），
  p 值：`p = 2*min(mean(Δ*<=0), mean(Δ*>=0))`，截断到 (0,1]。

### 3.3 配对检验
- **McNemar（准确率，精确双侧）**：`b=#(B 对 A 错)`、`c=#(A 对 B 错)`；
  `p = scipy.stats.binomtest(b, b+c, 0.5, alternative="two-sided").pvalue`（b+c=0 时 p=1）；
  统计量报告 `chi2 = (|b-c|-1)^2/(b+c)`（b+c>0），并注明是连续校正 McNemar 统计量；
  `Δacc = (b-c)/n`。另报告配对 bootstrap 的 Δacc 95%CI。
- **DeLong（仅 UCI AUC 主方法）**：实现快速 DeLong 成对检验（Sun & Xu 2014 结构分量法），
  返回 `auc_a, auc_b, z, p`（双侧正态）。自检：AUC 与 sklearn 一致（差 <1e-10）；
  同一模型 A=B 时 p≈1；用 5,000 次模拟零假设下 p 值近似均匀（允许粗检）。
- **配对 Bootstrap**（F1/AP/AUC）：见 3.2；AUC 的 DeLong 与配对 bootstrap 属于同一端点，
  主方法 UCI 用 DeLong、FashionMNIST 用配对 bootstrap（OvR 宏 AUC 不套二分类 DeLong），另一方法作敏感性分析。
  FashionMNIST 的 DeLong 敏感性：对 10 个 OvR AUC 分别做类别层 DeLong，报告每类 p（**不得平均 10 个 p 值**）。
- **Holm 校正**：每个数据集内 family = {accuracy, macro_f1, macro_auc, macro_ap}（m=4），
  输入各端点**预先指定的主方法**的原始 p（seed=0），`holm_adjust(pvals) -> adjusted`。
- 接口：
  ```python
  mcnemar_exact(y_true, pred_a, pred_b) -> {"b","c","delta_acc","statistic","p"}
  delong_auc_test(y_true, score_a, score_b) -> {"auc_a","auc_b","z","p"}
  holm_adjust(pvals: list[float]) -> list[float]
  ```

### 3.4 多种子汇总
- 主表：seed=0 点估计 + 95%CI；5 种子点估计的 `mean±SD`（ddof=1）与 `min–max`。
- 主推断只用 seed=0；seed 1–4 重复同一配对分析作为**训练随机性敏感性**（附录/图：森林图）。
- 不得把 5 个种子预测拼接成 5N 样本；不得用“最好的一个种子”当主结果。

## 4 样本量曲线（curves-eng：`src/sample_size_curves.py`）
- 输入：seed=0 的冻结预测（`results/predictions/*.npz`）；不重新训练。
- n 网格：FashionMNIST `[100,200,500,1000,2000,5000,10000]`；UCI `[100,200,500,1000,2000,5000,6000]`。
- 分层无放回子抽样（按真实类别比例分配每类样本数，最大余数法保证总和=n）；两模型**共用同一子样本**。
- 重复次数：`R=500`（accuracy、macro_f1 的 CI 宽度与功效）；`R=200`（macro_auc、macro_ap，且 bootstrap `B=200`）
  —— 在方法与论文中明确写出该 Monte Carlo 预算（精度目标曲线不受影响，仅 MC 波动略大）。
- 每个重复：两模型指标 + CI（accuracy Wilson；其余 bootstrap `B=500`（acc/f1）/`B=200`（auc/ap），
  两模型共享同一组 bootstrap 重采样索引）；配对检验 p（acc: 精确 McNemar；f1/ap: 配对 bootstrap；
  UCI auc: DeLong；FashionMNIST auc: 配对 bootstrap）。
- 输出 `results/metrics/sample_size_curves.json`：
  ```json
  {"fashion_mnist": {"n_list": [...], "R": {"accuracy": 500, "macro_f1": 500, "macro_auc": 200, "macro_ap": 200},
    "metrics": {"accuracy": {"ci_width_mean": {"100": 0.0}, "ci_width_median": {...}, "ci_width_p05": {...},
                              "ci_width_p95": {...}, "power": {...}, "n_precision": null, "n_power": null,
                              "target_halfwidth": 0.03, "target_power": 0.8, "main_metric": "accuracy"},
                "macro_f1": {...}, "macro_auc": {...}, "macro_ap": {...}},
    "recommended_n": null, "insufficient": false,
    "exploratory_power_mcnemar": {"n": [...], "power": [...], "note": "..."}}}
  ```
- 判据：`precision` = 主指标（FashionMNIST accuracy；UCI macro_f1）CI 平均半宽 ≤0.03 的最小 n；
  `power` = 重复中原始 p<0.05 的比例 ≥0.80 的最小 n（效应 = 全测试集 seed=0 观测到的配对效应）；
  二者都存在则 `recommended_n = max(...)`；若在最大 n 仍达不到 → `insufficient=true` 并写
  `exploratory_power_mcnemar`（用全测试集 b,c 四格概率模拟独立测试集 + 精确 McNemar，R=1000，明确标注"探索性"）。
- 图：`results/figures/fig_ci_power_{dataset}.png` 双面板：左=CI 宽度均值（阴影/误差棒为 MC 5–95 分位）vs n，
  含 0.03 半宽目标线（宽度 0.06 等价标注清楚）；右=功效 vs n，含 0.8 目标线、最大可用 n 竖线与 `recommended_n` 竖线。
  accuracy 与主指标必须画出；其余指标同图不同颜色（或各自归一化），图例清楚。
- 附加：对 seed=1 复核主趋势（可在 JSON 加 `"sensitivity_seed1"` 简表），论文中注明。

## 5 不平衡与排序反转（curves-eng：`src/imbalance_analysis.py`）
- 排序表：对每个 dataset × seed：两模型在 `accuracy / kappa / macro_f1 / macro_ap` 四指标上的排序（1=更优），
  标记是否存在“胜者不一致”（定义：四指标中两模型各自胜出的指标集合都非空）。
  输出 `results/metrics/ranking_reversal.json` 与 `results/tables/table4_ranking.csv`。
- UCI prevalence 敏感性：固定模型与预测概率（**不重新训练**），在测试集上按目标正类比例
  `π ∈ {0.05, 0.10, 0.22, 0.40}` 分层无放回重采样（每 π 重复 `R=200`，固定种子），
  重算 4 指标（accuracy、kappa、macro_f1、macro_ap），记录均值±SD 与两模型排序；
  seed=0 主分析，5 个种子方向一致性写入 JSON。输出 `results/metrics/prevalence_sensitivity.json`。
- 图：`results/figures/fig_prevalence_uci.png`（x=π，四个子图各一指标，两条线=两模型，误差棒=重采样 SD，
  标注指标/正类比例；注明"固定模型、仅改变测试集先验"）；`results/figures/fig_confusion_{dataset}.png`
  （seed=0，两模型并排混淆矩阵，行归一化+计数）；`results/figures/fig_metric_rank.png`（排序热图或分组条形）。

## 6 表格与图（analysis-eng：`src/make_tables.py`）
从 `results/metrics/*.json`、`results/metrics/*.npz`、`results/splits/*` 生成（数字必须脚本生成，禁止手写）：
1. `results/tables/table1_metrics_ci.{md,csv}`：列 `dataset|model|metric|seed0_estimate|ci_low|ci_high|ci_width|mean_5seeds|sd_5seeds|min_5seeds|max_5seeds`（指标 = 5 个；主指标加粗/标注）
2. `results/tables/table2_paired_tests.{md,csv}`：列 `dataset|metric|seed|delta|ci_low|ci_high|b|c|method|statistic|p_raw|p_holm`
   （accuracy: McNemar 精确 p + 连续校正统计量 + 配对 bootstrap CI；macro_f1/macro_ap: 配对 bootstrap；
   macro_auc: UCI=DeLong、FashionMNIST=配对 bootstrap；Holm 仅 seed=0 一行族内校正，其余种子 p_holm 记 NaN）
3. `results/tables/table3_hyperparams.{md,csv}`：超参选择过程（4 组配置 × 4 个 dataset×model 的验证损失与最终选择）
4. `results/tables/table4_ranking.{md,csv}`：排序反转表（由 imbalance_analysis 提供数据）
5. 附录 `results/tables/tableA1_per_seed_{dataset}.{md,csv}`：每种子的点估计与 95%CI（10 行/数据集）
- 图（除第 4、5 节已有的图外）：`results/figures/fig_forest_seeds.png`：
  两数据集 × 4 指标 × 5 种子 的 Δ 效应量点图（水平线=0，点=Δ，横轴=Δ，纵轴=指标；两数据集上下两行或两子图；
  主种子 seed=0 高亮）；`results/figures/fig_metrics_overview.png`：主指标点估计±CI 的两数据集总览图。
- 每张表同时输出 `.md`（论文可粘贴，booktabs 风格即可）与 `.csv`。

## 7 论文（paper-eng：`paper/paper.tex`、`paper/paper.pdf`、`paper/references.bib`）
- 中文，`\documentclass[11pt,a4paper]{ctexart}`，**xelatex 编译**；正文 8–10 页（不含附录/参考文献）。
- 结构（按 PDF 提交要求）：摘要（≤300 字）/ 1 引言（≤1 页）/ 2 数据与方法 / 3 结果 / 4 讨论 / 参考文献 / 附录。
- 必须包含：主指标选择理由（FashionMNIST=准确率、UCI=宏F1）；表 1（模型×指标×95%CI）；表 2（配对比较，含 b,c、统计量、p、效应量、Holm）；
  样本量双面板图；森林图；混淆矩阵；排序反转表；prevalence 敏感性图；超参表（附录）；种子与划分（附录，含 split sha256）；代码结构/复现命令（附录）。
- 统计口径必须与第 3–5 节一致（Wilson/分层Bootstrap百分位/精确McNemar/DeLong/Holm/种子汇总方式）；
  必须写清"CI 只反映测试样本抽样不确定性，不含重新训练全部随机性"；样本量规划写"观察性/回顾性"；
  若推荐样本量不足/超出 → 如实报告"现有测试集不足"。
- 图从 `results/figures/` **复制**到 `paper/figures/`（不要符号链接）；表格用生成好的 md 内容转 LaTeX（booktabs）。
- 参考文献（真实可查）：Wilson 1927; McNemar 1947; DeLong, DeLong & Clarke-Pearson 1988; Efron & Tibshirani 1993;
  Holm 1979; Xiao, Rasul & Vollgraf 2017 (Fashion-MNIST); Yeh & Lien 2009 (UCI); Saito & Rehmsmeier 2015 (PR/AP);
  Dietterich 1998 (approximate statistical tests); Bergstra & Bengio 2012（可选）。
- 编译：`cd paper && latexmk -xelatex -interaction=nonstopmode -halt-on-error paper.tex`，0 未定义引用/缺字。
- 另写 `paper/README_PAPER.md`（可选，说明论文与产物对应关系）。

## 8 目录与文件所有权（避免并行冲突）
```
topic1-classifier-uncertainty/
├─ README.md, requirements.txt, configs/config.json          # Lead
├─ docs/PROJECT_SPEC.md（本文件）                              # Lead
├─ data/raw/**（已下载）, data/processed/**                    # data-eng 生成 processed
├─ data/README_DATA.md                                        # data-eng
├─ src/data.py                                                # data-eng
├─ src/models.py, src/train.py                                # model-eng
├─ src/metrics_and_intervals.py, src/paired_tests.py, tests/  # stats-eng
├─ src/sample_size_curves.py, src/imbalance_analysis.py       # curves-eng
├─ src/make_tables.py, results/tables/, 部分 results/figures/ # analysis-eng
├─ results/{splits,predictions,metrics,logs}/                 # 各脚本写入
├─ paper/**                                                   # paper-eng
```

## 9 协作纪律
- 只改自己名下文件；产物路径/字段/命名严格一致；发现契约问题先发消息给 Lead，不要自行改契约。
- 每个脚本必须能从项目根运行；写完必须自测（冒烟 + 关键断言），再汇报。
- 严禁把测试集用于任何选择（超参、早停、阈值、模型挑选、种子挑选）；所有选择只用 val。
- **一旦查看测试集结果，不得回头修改模型/超参/种子**（本次执行顺序：划分→训练→冻结预测→统计→曲线→论文）。
- 汇报格式：完成项、产物路径、自测证据（贴关键数字/命令输出）、遗留问题、下一步依赖。
- 训练/长任务由 Lead 统一调度；其他人不要并行跑训练。
