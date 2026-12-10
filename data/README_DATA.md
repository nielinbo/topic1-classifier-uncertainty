# 数据说明（data/README_DATA.md）

> 本文件由 `python src/data.py --prepare` 依据 `src/data.py` 的 `write_readme_data()` **自动生成**，
> 其中文件大小、SHA-256、行数、正类比例、划分哈希均由脚本从数据实时计算并校验。请勿手工修改；
> 数据变化后重新运行 `python src/data.py --prepare` 即可刷新。

## 0 快速校验

- 划分种子 `split_seed = 2025`（契约 1.2）；全部随机性显式使用 `np.random.RandomState(2025)`。
- FashionMNIST 划分 SHA-256：`f48a62e0c1ccfcc82a6f32b7926527ed554f054f94577ee30e91ae478b127ae0`
- UCI 划分 SHA-256：`c5aab6595396cb0d05b2aa0af4966b5cdff808a38ad7d91f68c47a2e3fea5797`

复现命令（均在项目根目录执行）：

```bash
python src/data.py --prepare     # 校验原始文件 -> 生成缓存/划分/预处理参数/本文件
python src/data.py --selfcheck   # 打印并断言全部数据层自检项
```

## 1 FashionMNIST（图像多分类，C=10）

### 1.1 来源

- 官方镜像：<http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/>
- 发布方：Zalando Research（Han Xiao, Kashif Rasul, Roland Vollgraf）
- 许可：**MIT License**
- 引用：Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for
  Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.

### 1.2 原始文件（`data/raw/fashion-mnist/`）

| 文件 | 大小（字节） | SHA-256 |
|---|---|---|
| `train-images-idx3-ubyte.gz` | 26,421,880 | `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84` |
| `train-labels-idx1-ubyte.gz` | 29,515 | `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845` |
| `t10k-images-idx3-ubyte.gz` | 4,422,102 | `346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073` |
| `t10k-labels-idx1-ubyte.gz` | 5,148 | `67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5` |

### 1.3 下载命令

```bash
mkdir -p data/raw/fashion-mnist && cd data/raw/fashion-mnist
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fLO "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f"
done
```

### 1.4 规模与类别

- 官方训练集 60,000 张 + 官方测试集 10,000 张；28×28 灰度图像
  的 uint8 像素，按行优先展平为 784 维。
- 10 个类别（顺序 0..9）：T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot。

| 类别名 | 标签 | 官方训练集条数 | 官方测试集条数 |
|---|---|---|---|
| T-shirt/top | 0 | 6000 | 1000 |
| Trouser | 1 | 6000 | 1000 |
| Pullover | 2 | 6000 | 1000 |
| Dress | 3 | 6000 | 1000 |
| Coat | 4 | 6000 | 1000 |
| Sandal | 5 | 6000 | 1000 |
| Shirt | 6 | 6000 | 1000 |
| Sneaker | 7 | 6000 | 1000 |
| Bag | 8 | 6000 | 1000 |
| Ankle boot | 9 | 6000 | 1000 |

### 1.5 划分（`results/splits/splits.json` 的 `fashion_mnist` 字段）

- `np.random.RandomState(2025).permutation(60000)` 的前 50,000 个为
  `train_idx`、后 10,000 个为 `val_idx`（均为官方训练集内下标）；
  `test_idx = 0..9999`（官方测试集原顺序）。
- 大小：train 50,000 / val 10,000 / test 10,000。
- 划分 SHA-256：`f48a62e0c1ccfcc82a6f32b7926527ed554f054f94577ee30e91ae478b127ae0`（算法见契约 1.2）。
- 划分内部类别计数：train {T-shirt/top:5024, Trouser:4985, Pullover:5026, Dress:5023, Coat:4981, Sandal:5030, Shirt:4999, Sneaker:4977, Bag:4983, Ankle boot:4972}

### 1.6 缓存与预处理

- 缓存：`data/processed/fashion_mnist_cache.npz`，键与形状：
  `x_train` uint8 (60000, 784)、`y_train` uint8 (60000,)、
  `x_test` uint8 (10000, 784)、`y_test` uint8 (10000,)。
- 预处理（参数只在训练集拟合，写入 `results/splits/preprocess.json`）：
  `x/255.0` 后再按训练集全局单标量标准化，mean = 0.28636619，
  std = 0.35327536；输出 float32。

## 2 UCI Default of Credit Card Clients（表格二分类）

### 2.1 来源

- UCI Machine Learning Repository，Dataset ID 350：
  <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- 许可：**CC BY 4.0**
- 引用：Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the
  predictive accuracy of probability of default of credit card clients*. Expert Systems with
  Applications, 36(2), 2473–2480.

### 2.2 原始文件（`data/raw/uci/`）

| 文件 | 大小（字节） | SHA-256 |
|---|---|---|
| `UCI_Credit_Card.csv` | 2,862,995 | `a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1` |

### 2.3 下载与转换命令

```bash
mkdir -p data/raw/uci && cd data/raw/uci
# 官方 zip（内含 default of credit card clients.xls，2 行表头：第 2 行为中文描述）
curl -fL -o default_of_credit_card_clients.zip \
  "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
unzip default_of_credit_card_clients.zip

# 本仓库使用 30000×25 的 CSV 版本（列名与官方 xls 一致；data.py 也支持直接读 xls）：
# 由官方 xls 转 CSV 的等价命令（列顺序 ID, LIMIT_BAL, ..., default payment next month）：
python -c "import pandas as pd; df = pd.read_excel('default of credit card clients.xls', header=0, skiprows=[1]); df.to_csv('UCI_Credit_Card.csv', index=False, encoding='utf-8')"
```

`--prepare` 会强制校验上表 SHA-256（当前仓库使用的 CSV 为 30,000 行 × 25 列）。

### 2.4 规模、标签与正类比例

- 行数：30,000（= 契约 `n_total`），列数 25（ID + 23 特征 + 标签）。
- 标签列：`default payment next month`（规范化为 `default`），1 = 违约（正类）。
- 正类：6,636 条 / 30,000 条 = **22.1200%**；负类 23,364 条。
- 校验：`src/data.py` 断言正类条数 == 6636（比例 0.2212）。

### 2.5 划分（`results/splits/splits.json` 的 `uci` 字段）

按标签分层：每类内部 `np.random.RandomState(2025)` 置换，
`n_train = round(0.7*n_c)`、`n_val = round(0.1*n_c)`、其余为 test；下标记为缓存行号。

| 划分 | 条数 | 负类(0) | 正类(1) | 正类比例 |
|---|---|---|---|---|
| train | 21000 | 16355 | 4645 | 22.1190% |
| val | 3000 | 2336 | 664 | 22.1333% |
| test | 6000 | 4673 | 1327 | 22.1167% |

- 划分 SHA-256：`c5aab6595396cb0d05b2aa0af4966b5cdff808a38ad7d91f68c47a2e3fea5797`（算法见契约 1.2）。

### 2.6 缓存与预处理

- 缓存：`data/processed/uci_cache.csv`，30000 行 = 23 特征 + `default` 标签，列顺序固定：
  数值列 ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']，
  类别列 ['SEX', 'EDUCATION', 'MARRIAGE']，最后 `default`；丢弃 `ID`，行序 = 原始数据行序。
- 预处理（参数只在训练集拟合，写入 `results/splits/preprocess.json`）：
  - one-hot：SEX / EDUCATION / MARRIAGE，类别集合**仅取自训练集**（升序），未知类别 → 全 0 行；
    训练集类别：SEX = [1, 2]；EDUCATION = [0, 1, 2, 3, 4, 5, 6]；MARRIAGE = [0, 1, 2, 3]。
  - 数值标准化：20 列，(x-mean_train)/std_train，std=0 时置 1；
  - 最终特征维数：20（数值）+ 13（one-hot）= **33**；特征顺序为数值列在前、one-hot 列在后。

数值列训练集 mean / std：

| 数值列 | mean_train | std_train |
|---|---|---|
| `LIMIT_BAL` | 167834.937143 | 129545.440004 |
| `AGE` | 35.540524 | 9.235742 |
| `PAY_0` | -0.020714 | 1.119055 |
| `PAY_2` | -0.138286 | 1.194241 |
| `PAY_3` | -0.168810 | 1.194762 |
| `PAY_4` | -0.222524 | 1.169150 |
| `PAY_5` | -0.265571 | 1.133639 |
| `PAY_6` | -0.284429 | 1.155321 |
| `BILL_AMT1` | 51109.801286 | 73379.904108 |
| `BILL_AMT2` | 49139.429286 | 71065.826549 |
| `BILL_AMT3` | 47019.006476 | 69530.580160 |
| `BILL_AMT4` | 43248.163524 | 64231.309812 |
| `BILL_AMT5` | 40272.183048 | 60655.222709 |
| `BILL_AMT6` | 38911.963429 | 59346.167324 |
| `PAY_AMT1` | 5661.169524 | 16490.155404 |
| `PAY_AMT2` | 5980.802476 | 25156.083470 |
| `PAY_AMT3` | 5188.596619 | 17081.894386 |
| `PAY_AMT4` | 4881.636952 | 16139.794705 |
| `PAY_AMT5` | 4835.829619 | 15469.177489 |
| `PAY_AMT6` | 5228.247762 | 17706.117515 |

## 3 自检与确定性

- `python src/data.py --selfcheck` 打印并断言：三划分两两无交集、并集=全集、
  UCI 每类每划分分层比例误差 ≤ 1、类别计数、缓存与 splits 一致、划分/原始文件哈希、
  one-hot 维数与最终特征维数一致。
- `--prepare` 幂等：原始文件 SHA-256 校验 → 已存在且一致的缓存不重写 → 划分/预处理参数/本文件
  重新计算后与已有产物比对，重复运行的 `splits.json`、`splits_sha256.txt`、`preprocess.json`、
  本文件逐字节一致。

