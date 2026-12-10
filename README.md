# 题目一：分类器评价的不确定性 — 指标置信区间、模型比较与样本量规划

> 大数据分析计算机基础 · 期末论文题目一（课程作业）
> 数据：FashionMNIST + UCI Default of Credit Card Clients；模型：多项逻辑回归 vs MLP；
> 核心不是刷精度，而是**正确区分“测试样本抽样不确定性”与“训练随机性”**，并保证所有区间估计、
> 配对检验与功效分析**不泄漏测试集**。

## 1. 研究问题（预注册）

- **RQ1 模型比较**：同一测试集上，逻辑回归（A）与 MLP（B）的准确率、宏 F1、AUC、AP 是否存在配对差异？
  效应量 \(\Delta_m=\text{metric}_m(B)-\text{metric}_m(A)\)，双侧检验 \(\alpha=0.05\)，多重比较用 Holm。
- **RQ2 评价不确定性**：各指标及模型间差异的 95% 置信区间多宽？测试样本量 \(n\) 增大时区间如何缩窄、
  检验功效如何变化？“至少需要多少测试样本”？
- **RQ3 指标排序一致性**：类别不平衡 / 不同正类比例下，准确率、Kappa、宏 F1、AP 的模型排序是否会反转？

**主指标（预先指定）**：FashionMNIST = **准确率**（10 类基本均衡，可用 Wilson 区间 + McNemar）；
UCI = **宏 F1**（正类仅约 22%，准确率会被多数类主导）。其余指标为次要指标。

## 2. 数据与划分（固定种子 2025）

| 数据集 | 训练 | 验证 | 测试 | 说明 |
|---|---|---|---|---|
| FashionMNIST | 50,000 | 10,000 | 10,000 | 官方训练集按 `RandomState(2025)` 置换划分，官方测试集固定 |
| UCI Default of Credit Card Clients | 21,000 | 3,000 | 6,000 | 按标签分层 70/10/20（正类 22.12%） |

- 划分索引与 SHA-256：`results/splits/splits.json`、`results/splits/splits_sha256.txt`
- 预处理仅在训练集拟合（FashionMNIST 均值方差；UCI one-hot + 数值标准化），参数：
  `results/splits/preprocess.json`
- 训练种子：`0,1,2,3,4`；**seed=0 为预先指定的主推断种子**，其余 4 个只用于评价训练随机性。

## 3. 模型与训练

| 模型 | FashionMNIST | UCI |
|---|---|---|
| 多项逻辑回归 `logreg` | `Linear(784→10)` | `Linear(d→1)` + sigmoid |
| MLP `mlp` | `784→256→10`（ReLU） | `d→64→32→1`（ReLU） |

Adam、batch=256、验证损失早停（patience=5）、超参网格 `lr∈{1e-3,3e-3}×weight_decay∈{0,1e-4}`
**仅用 seed=0 验证集**选择一次后固定（`configs/selected_hyperparams.json`）。CPU 训练，全流程确定性。

## 4. 统计方法

| 指标 | 点估计 | 95% CI |
|---|---|---|
| 准确率 | 样本正确率 | Wilson 区间 |
| 宏 F1 / 宏 AUC / 宏 AP | sklearn 口径（AP=average precision） | 分层 Bootstrap 百分位（B=5000，固定种子） |

- **McNemar 精确双侧检验**比较准确率（b,c 报告）；
- **配对 Bootstrap**（两模型共享重采样索引）比较宏 F1 / AUC / AP；
- **DeLong 检验**比较 UCI AUC（FashionMNIST 宏 AUC 用配对 Bootstrap，另做逐类 DeLong 敏感性）；
- **Holm 校正**：每个数据集内 4 个指标端点为一个 family；
- 多种子：seed=0 主推断 + 5 种子均值±SD（ddof=1）+ 其余种子方向一致性；
- 样本量曲线：分层无放回子抽样（两模型共用子样本），CI 宽度与功效随 n 变化，
  给出精度目标（半宽 ≤0.03）与功效目标（≥0.8）下的建议样本量；
- 不平衡敏感性：UCI 固定模型、按 \(\pi\in\{5\%,10\%,22\%,40\%\}\) 重采样测试集，观察指标与排序反转。

## 5. 目录结构

```
topic1-classifier-uncertainty/
├─ README.md                     # 本文件
├─ requirements.txt
├─ configs/
│  ├─ config.json                # 全局配置（种子、网格、B、n 网格、路径）
│  └─ selected_hyperparams.json  # 验证集选出的超参（4 组记录）
├─ data/
│  ├─ raw/                       # 原始数据（FashionMNIST IDX、UCI CSV）
│  ├─ processed/                 # 缓存（IDX 解析结果、UCI 规整 CSV）
│  └─ README_DATA.md             # 数据来源/许可/引用/校验和
├─ src/
│  ├─ config.py                  # 配置加载器
│  ├─ data.py                    # 数据解析、划分、预处理、缓存、哈希
│  ├─ models.py                  # 两个模型
│  ├─ train.py                   # 20 次确定性训练 + 超参选择
│  ├─ metrics_and_intervals.py   # 指标、Wilson、分层/配对 Bootstrap
│  ├─ paired_tests.py            # McNemar、DeLong、Holm
│  ├─ sample_size_curves.py      # CI 宽度–n / 功效–n 曲线
│  ├─ imbalance_analysis.py      # 排序反转 + UCI prevalence 敏感性
│  └─ make_tables.py             # 表 1/2/3/4 与森林图等
├─ scripts/
│  └─ verify_artifacts.py        # 全产物自检（test_idx/概率/指标/哈希/支持数）
├─ tests/                        # 自检测试（Wilson/DeLong/McNemar/配对 bootstrap）
├─ results/
│  ├─ splits/                    # 划分索引 + sha256 + 预处理参数
│  ├─ predictions/               # 逐样本 y_true/y_pred/prob/test_idx
│  ├─ metrics/                   # 每次训练的指标 JSON、曲线、敏感性
│  ├─ tables/                    # 论文表格（md + csv）
│  ├─ figures/                   # 论文图（300dpi）
│  └─ logs/                      # 训练日志
├─ paper/                        # paper.tex / paper.pdf / references.bib
└─ docs/PROJECT_SPEC.md          # 工程规范（团队契约）
```

## 6. 复现步骤

```powershell
python -m pip install -r requirements.txt

# (1) 数据准备：解析 IDX、UCI 规整、划分、预处理参数、缓存（幂等）
python src/data.py --prepare
python src/data.py --selfcheck

# (2) 超参选择（仅验证集）+ 20 次正式训练（2 数据集 × 2 模型 × 5 种子；可续跑）
python src/train.py --select-hparams
python src/train.py --run-all

# (3) 统计推断：CI、McNemar/DeLong、配对 Bootstrap、Holm、多种子汇总
python src/make_tables.py

# (4) 样本量曲线（CI 宽度–n / 功效–n）与不平衡敏感性
python src/sample_size_curves.py
python src/imbalance_analysis.py

# (5) 自检测试与全产物校验
python tests/test_selfchecks.py          # Wilson/DeLong/McNemar/配对 bootstrap 的 14 项单测
python scripts/verify_artifacts.py       # 20 次训练的 test_idx/概率/指标/哈希/支持数 全量校验

# (6) 论文
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error paper.tex
```

## 7. 关键结果（数字全部由 `results/` 脚本生成，见 `results/tables/`、`results/metrics/summary_facts.json`）

**主结果（seed=0，测试集；Bootstrap B=5000，Δ = MLP − 逻辑回归）**

| 数据集 | 主指标 | 逻辑回归 | MLP | Δ [95% CI] | 检验 | Holm p |
|---|---|---|---|---|---|---|
| FashionMNIST | accuracy | 0.8406 [0.8333, 0.8476] | **0.8856** [0.8792, 0.8917] | **+0.0450** [0.0390, 0.0510] | 精确 McNemar | 1.9e-47 |
| UCI | macro-F1 | 0.6259 [0.6102, 0.6410] | **0.6846** [0.6690, 0.6992] | **+0.0587** [0.0467, 0.0704] | 配对 Bootstrap | 6e-4 |

- **FashionMNIST：4 个指标（accuracy / macro-F1 / 宏 AUC / 宏 AP）Holm 校正后全部显著**；
  5 个种子上 Δaccuracy = 0.0440 ± 0.0047，全部为正。
- **UCI：4 个指标 Holm 后全部显著**；macF1 的 5 种子 Δ 全部同号（0.0569 ± 0.0057），
  而 accuracy 的差异很小（Δ=+0.0063）且种子间不稳定（seed1 p=0.06、seed4 p=0.10，CI 含 0）——
  这支持"UCI 用宏 F1 而非准确率作为主指标"的设计。
- **AUC 检验**：UCI 用 DeLong（Δ=+0.0559, z=8.65, p=5e-18）；FashionMNIST 宏 AUC 用配对 Bootstrap
  （Δ=+0.0075），另做 10 个逐类 OvR DeLong 敏感性（9/10 类 p<0.05；不平均 p 值）。
- **5 种子稳定性（mean ± SD, ddof=1）**：FM accuracy logreg 0.8418±0.0019 / mlp 0.8858±0.0030；
  UCI macro-F1 logreg 0.6261±0.0064 / mlp 0.6831±0.0016 —— 训练随机性远小于模型间差异。
- **排序反转**：自然先验下两数据集 × 5 种子 **0/5 反转**（MLP 在 accuracy/Kappa/macro-F1/AP 四指标全胜）；
  UCI **先验偏移后才出现反转**：π=5% 时 accuracy 胜者翻转为逻辑回归（Δacc=−0.0228），而 Kappa/macro-F1/AP
  仍为 MLP；π=10% 同样翻转（Δacc=−0.0142）；π=22%/40% 不反转（5 个种子方向 100% 一致）。
- **建议测试样本量**（主指标 CI 平均半宽 ≤0.03 且功效 ≥0.8；预注册 R=500/200，实际因算力预算降级为
  accuracy/macro-F1 R=300、AUC/AP R=100、B=500/100，`results/metrics/sample_size_curves.json` 有
  `budget_degraded` 标记）：
  - FashionMNIST（accuracy）`n_precision=500`、`n_power=500` → **建议 n=500**（现有 10000 足够）；
  - UCI（macro-F1）`n_precision=2000`、`n_power=500` → **建议 n=2000**（现有 6000 足够）。
  - 注意：UCI 若以 accuracy 为端点，n=N_test 处的 power 是"有限测试集 artifact"，独立测试集模拟显示
    仍需超过现有 6000 条；这正是本文以 macro-F1 为主指标的理由之一。
  - 详见 `results/figures/fig_ci_power_*.png` 与 `results/metrics/sample_size_curves.json`。

> 说明：`results/models` 无需保存——本次实验全部产物为**逐样本概率 + 预测**（`results/predictions/`，
> 32 MB 级）与指标 JSON；测试集指标可由此完全复算。

## 8. 复现性与防泄漏声明

- 所有随机性固定：`split_seed=2025`、`train_seeds=[0..4]`、Bootstrap 种子由 SHA-256 派生
  （`configs/config.json` 的 `bootstrap.seed`）；同一命令重复运行结果逐位一致。
- 执行顺序：**保存划分 → 训练（只用 val 早停/选超参）→ 冻结测试预测 → 统计推断 → 曲线/敏感性 → 写作**；
  测试集从未参与任何超参、早停、阈值或模型选择。
- CI 只反映“固定模型、固定划分下测试样本抽样”的不确定性，不含重新训练的随机性；
  多种子分析用于量化后者。
