# 论文说明（paper/README_PAPER.md）

本目录是《大数据分析计算机基础》期末论文题目一「分类器评价的不确定性」的中文论文。
正文由 `paper.tex`（XeLaTeX + ctexart）生成 `paper.pdf`，参考文献在 `references.bib`，
图片从 `results/figures/` 复制到 `figures/`。

## 编译与状态（2026-12-10 终稿）

```powershell
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error paper.tex
```

- 编译成功（EXIT=0），共 **15 页**；**正文 10 页**（第 1–10 页，参考文献从第 11 页开始，
  附录第 12–15 页）。
- `paper.log`：0 个未定义引用/交叉引用、0 个缺字（`Missing character`）、0 个 error、
  0 个 overfull。
- 摘要 272 个汉字（≤300）；正文 8–10 页要求满足。

## 最终文件

- `paper.tex`：论文源码（自包含，表格数字已按 `results/` 核对内联）。
- `paper.pdf`：终稿 PDF。
- `references.bib`：11 条真实可查文献，正文均有 `\cite`。
- `figures/`：8 张图（`fig_ci_power_fashion_mnist.png`、`fig_ci_power_uci.png`、
  `fig_forest_seeds.png`、`fig_confusion_fashion_mnist.png`、`fig_confusion_uci.png`、
  `fig_prevalence_uci.png`、`fig_metrics_overview.png`、`fig_metric_rank.png`），
  均 Copy-Item 自 `results/figures/`；正文用 6 张（图 1–6），附录用 2 张（图 A1–A2）。
- `README_PAPER.md`：本文件。

## 数字来源

| 论文位置 | 来源 |
|---|---|
| 表 1（指标×CI×5 种子） | `results/tables/table1_metrics_ci.csv`（`summary_facts.json` 同源） |
| 表 2（配对比较 + Holm） | `results/tables/table2_paired_tests.csv` |
| 表 3（样本量最终结果） | `results/metrics/sample_size_curves.json` |
| 表 4（排序反转） | `results/tables/table4_ranking.csv` / `ranking_reversal.json` |
| 表 A1（超参数选择） | `results/tables/table3_hyperparams.csv` / `configs/selected_hyperparams.json` |
| 表 A2/A3（逐种子 CI） | `results/tables/tableA1_per_seed_{fashion_mnist,uci}.csv` |
| 表 A4（逐类 DeLong） | `results/metrics/summary_facts.json` → `sensitivity.fashion_mnist_delong_ovr` |
| 表 A5（划分哈希/许可） | `results/splits/splits_sha256.txt`、`data/README_DATA.md` |
| 图 1–6、图 A1–A2 | `results/figures/fig_*.png`（图题注明文件名） |
| 3.5 患病率数字 | `results/metrics/prevalence_sensitivity.json`（`summary_facts.json` 同源） |
| 3.3/3.4 森林图与样本量 | `results/figures/fig_forest_seeds.png`、`sample_size_curves.json` |

## 样本量曲线（3.4 节）的最终口径

`results/metrics/sample_size_curves.json` 已是最终版（`provisional=false`）。实际 Monte Carlo
预算因总体运行时间上限降级：准确率/宏 F1 为 `R=300, B=500`，宏 AUC/宏 AP 为 `R=100, B=100`
（准确率用 Wilson）；预注册值为 `R=500/500/200/200`、`B=500/500/200/200`。该实际值已写入
本文 2.5 节、3.4 节、表 3 与附录 C（`meta.budget_degraded=true`）。

最终结论（seed 0 冻结预测；`sensitivity_seed1` 复核一致）：

- FashionMNIST（主指标 accuracy）：`n_precision=500`、`n_power=500`、`recommended_n=500`、
  `insufficient=false`；CI 平均宽度 0.1338（n=100）→0.0600（500）→0.0134（10000），
  功效 0.18→0.897（500）→1.00。
- UCI（主指标 macro-F1）：`n_precision=2000`、`n_power=500`、`recommended_n=2000`、
  `insufficient=false`；n=2000 时 CI 平均宽度 0.0526（半宽 0.0263），功效 0.86（500）→1.00（2000）。
- 两个 caveat 已写入 3.4：①UCI accuracy 在 n=6000 的 power=1.0 是有限测试集 artifact，
  独立测试集 McNemar 模拟（`exploratory_power_mcnemar`，R=1000）在 n=6000 仅 0.534，
  若以 accuracy 为判据应报告“现有测试集不足”；②UCI 主指标 macro-F1 的
  `recommended_n=2000<N_test`，不受该 artifact 影响。
