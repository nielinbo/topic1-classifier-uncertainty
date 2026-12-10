# -*- coding: utf-8 -*-
"""数据层：FashionMNIST / UCI 信用违约的解析、缓存、划分、预处理与自检。

契约：``docs/PROJECT_SPEC.md`` 第 1 节。主要接口（供 ``src/train.py`` 等 import）::

    load_fashion_mnist(root) -> dict        # 走 data/processed/fashion_mnist_cache.npz
    load_uci(root) -> pd.DataFrame          # 走 data/processed/uci_cache.csv
    get_splits(root) -> dict                # 读 results/splits/splits.json（并校验哈希）
    build_splits(root) -> dict              # 生成/复算并保存 splits（幂等）
    preprocess_dataset(dataset, x_train_raw, x_val_raw, x_test_raw, splits, root)
        -> (x_tr, x_val, x_te, params)      # 三份 *已按 splits 取好子集* 的原始数据
    prepare_all(root) -> None               # 缓存 -> 划分 -> 预处理参数 -> README_DATA.md

额外便利接口（契约外，不改变契约语义；供 model-eng 使用）::

    load_split_arrays(root, dataset) -> dict   # 原始（未预处理）三划分 + 标签
    load_preprocessed(root, dataset) -> dict   # 预处理后的 float32 数组 + 参数

CLI（从项目根运行）::

    python src/data.py --prepare     # 一次跑通；幂等，重复运行产物逐字节一致
    python src/data.py --selfcheck   # 打印并断言全部自检项（缓存后秒级）

关键约定
--------
- 划分随机性：全部使用显式 ``np.random.RandomState(SPLIT_SEED)``（2025），不用全局随机状态、
  不用 Python ``hash()``；同一命令重复运行产物逐字节一致。
- FashionMNIST：``train``/``val`` 是**官方训练集内**下标（0..59999），``test`` 是**官方测试集内**
  下标（0..9999，原顺序）。UCI：下标是 ``data/processed/uci_cache.csv`` 的**行号**（0..29999，
  缓存行序 = 原始数据行序）。
- ``splits[ds]["sha256"]`` = SHA-256(
      train_idx.astype(int64).tobytes() + val_idx.astype(int64).tobytes()
    + test_idx.astype(int64).tobytes() + str(SPLIT_SEED).encode("utf-8") )
- ``splits[ds]["sha256_inputs"]`` = SHA-256(按 ``_FM_RAW_FILES``/UCI 候选顺序拼接原始文件字节)。
- 预处理参数只在**训练集**上拟合；UCI one-hot 类别集合仅取自训练集（升序），未知类别 -> 全 0 行。
- ``preprocess_dataset`` 不做行子集：调用方必须先按 splits 下标取子集；返回行序与传入行序一致
  （因此 ``x_te`` 的行序 == ``splits[ds]["test_idx"]`` 的顺序）。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import CONFIG, ROOT, class_names

# --------------------------------------------------------------------------------------
# 常量（唯一来源：configs/config.json）
# --------------------------------------------------------------------------------------
SPLIT_SEED = int(CONFIG["split_seed"])                      # 2025
DATASETS = ("fashion_mnist", "uci")

_FM_CFG = CONFIG["datasets"]["fashion_mnist"]
_UCI_CFG = CONFIG["datasets"]["uci"]

FM_CLASSES = [str(c) for c in class_names("fashion_mnist")]
FM_IN_DIM = int(_FM_CFG["in_dim"])                          # 784
FM_IMG_SHAPE = (int(_FM_CFG["img_shape"][0]), int(_FM_CFG["img_shape"][1]))
FM_N_TRAIN_OFFICIAL = int(_FM_CFG["n_train_official"])      # 60000
FM_N_TEST_OFFICIAL = int(_FM_CFG["n_test_official"])        # 10000
FM_N_TRAIN = int(_FM_CFG["n_train"])                        # 50000
FM_N_VAL = int(_FM_CFG["n_exported_val"])                   # 10000
FM_N_TEST = int(_FM_CFG["n_test"])                          # 10000

UCI_CLASSES = [str(c) for c in class_names("uci")]
UCI_ID_COLUMN = str(_UCI_CFG["id_column"])                  # "ID"
UCI_LABEL_RAW = str(_UCI_CFG["label_column"])               # "default payment next month"
UCI_LABEL = "default"
UCI_NUMERIC_COLUMNS = [str(c) for c in _UCI_CFG["numeric_columns"]]
UCI_CATEGORICAL_COLUMNS = [str(c) for c in _UCI_CFG["categorical_columns"]]
#: 预处理后特征列顺序：数值列（数值标准化）在前，one-hot 列在后。
UCI_FEATURE_COLUMNS = UCI_NUMERIC_COLUMNS + UCI_CATEGORICAL_COLUMNS
UCI_N_FEATURES_IN = len(UCI_FEATURE_COLUMNS)                # 23
UCI_N_TOTAL = int(_UCI_CFG["n_total"])                      # 30000
UCI_TRAIN_FRACTION = 0.7
UCI_VAL_FRACTION = 0.1
#: 官方数据的正类（违约）条数与比例，用于行数 / 比例校验（SHA-256 已锁定的文件必过）。
UCI_EXPECTED_POSITIVES = 6636
UCI_EXPECTED_POSITIVE_RATE = 0.2212

_FM_RAW_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)
_UCI_RAW_CANDIDATES = (
    "UCI_Credit_Card.csv",
    "default_of_credit_card_clients.csv",
    "default_of_credit_card_clients.xls",
    "default_of_credit_card_clients.xlsx",
)
#: 预期原始文件 SHA-256（Lead 下载版本；--prepare 强制校验，--selfcheck 打印比较）。
_EXPECTED_RAW_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "UCI_Credit_Card.csv": "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1",
}
_EXPECTED_RAW_SIZE = {
    "train-images-idx3-ubyte.gz": 26421880,
    "train-labels-idx1-ubyte.gz": 29515,
    "t10k-images-idx3-ubyte.gz": 4422102,
    "t10k-labels-idx1-ubyte.gz": 5148,
    "UCI_Credit_Card.csv": 2862995,
}

_FM_CHUNK_ROWS = 2048  # 分块计算均值/方差，避免 float64 上转造成数 GB 峰值内存

# --------------------------------------------------------------------------------------
# 小型工具
# --------------------------------------------------------------------------------------

def _require(condition: bool, message: str, error: type[BaseException] = RuntimeError) -> None:
    if not condition:
        raise error(message)


def _printf(*parts: object) -> None:
    print(*parts, flush=True)


def _root_path(root: Path | str | None) -> Path:
    return Path(ROOT if root is None else root)


def _raw_dir(root: Path, dataset: str) -> Path:
    """原始数据目录：契约 1.1 的目录名为 ``fashion-mnist`` / ``uci``（前者带连字符）。"""
    raw_name = {"fashion_mnist": "fashion-mnist", "uci": "uci"}[str(dataset)]
    return root / "data" / "raw" / raw_name


def _processed_dir(root: Path) -> Path:
    out = root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _splits_dir(root: Path) -> Path:
    out = root / "results" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_text(path: Path, text: str) -> None:
    """UTF-8 + 固定 ``\\n`` 换行写入（保证跨运行逐字节一致）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _read_json(path: Path) -> object:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, obj: object) -> None:
    _write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _file_info(path: Path, combined_hasher: "hashlib._Hash | None" = None) -> dict:
    """返回 ``{"path","size","sha256"}``；同时可把文件字节喂给 ``combined_hasher``。"""
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
            if combined_hasher is not None:
                combined_hasher.update(chunk)
    return {"path": path, "size": path.stat().st_size, "sha256": sha.hexdigest()}


def _raw_file_report(root: Path, strict: bool = True) -> dict:
    """原始文件大小 / SHA-256 报告；``strict=True`` 时缺文件或哈希不符直接抛错。

    返回 ``{"fashion_mnist": {文件名: {"path","size","sha256"}},
             "uci": {文件名: {...}},
             "_inputs_digest": {"fashion_mnist": "hex", "uci": "hex"}}``。
    """
    report: dict = {"fashion_mnist": {}, "uci": {}, "_inputs_digest": {}}

    fm_hasher = hashlib.sha256()
    fm_dir = _raw_dir(root, "fashion_mnist")
    for name in _FM_RAW_FILES:
        path = fm_dir / name
        if not path.is_file():
            message = f"缺少 FashionMNIST 原始文件：{path}（见 data/README_DATA.md 的下载命令）"
            _require(not strict, message, FileNotFoundError)
            report["fashion_mnist"][name] = {"path": None, "size": None, "sha256": None}
            continue
        info = _file_info(path, fm_hasher)
        expected_sha = _EXPECTED_RAW_SHA256.get(name)
        expected_size = _EXPECTED_RAW_SIZE.get(name)
        if strict and expected_sha is not None and info["sha256"] != expected_sha:
            raise RuntimeError(f"{name} SHA-256 不符：实际 {info['sha256']}，预期 {expected_sha}")
        if strict and expected_size is not None and info["size"] != expected_size:
            raise RuntimeError(f"{name} 大小不符：实际 {info['size']}，预期 {expected_size}")
        report["fashion_mnist"][name] = info
    report["_inputs_digest"]["fashion_mnist"] = fm_hasher.hexdigest()

    uci_hasher = hashlib.sha256()
    uci_dir = _raw_dir(root, "uci")
    uci_path = None
    for name in _UCI_RAW_CANDIDATES:
        if (uci_dir / name).is_file():
            uci_path = uci_dir / name
            break
    if uci_path is None:
        message = (
            f"缺少 UCI 原始文件（在 {uci_dir} 下未找到 {_UCI_RAW_CANDIDATES}）；"
            "见 data/README_DATA.md 的下载命令"
        )
        _require(not strict, message, FileNotFoundError)
        report["uci"][_UCI_RAW_CANDIDATES[0]] = {"path": None, "size": None, "sha256": None}
    else:
        info = _file_info(uci_path, uci_hasher)
        expected_sha = _EXPECTED_RAW_SHA256.get(uci_path.name)
        expected_size = _EXPECTED_RAW_SIZE.get(uci_path.name)
        if strict and expected_sha is not None and info["sha256"] != expected_sha:
            raise RuntimeError(
                f"{uci_path.name} SHA-256 不符：实际 {info['sha256']}，预期 {expected_sha}"
            )
        if strict and expected_size is not None and info["size"] != expected_size:
            raise RuntimeError(f"{uci_path.name} 大小不符：实际 {info['size']}，预期 {expected_size}")
        report["uci"][uci_path.name] = info
    report["_inputs_digest"]["uci"] = uci_hasher.hexdigest()
    return report


# --------------------------------------------------------------------------------------
# IDX 解析（自实现，不依赖 torchvision 下载）
# --------------------------------------------------------------------------------------

def _read_idx_uint8(path: Path) -> np.ndarray:
    """读取 IDX 格式（uint8）文件，返回 ``dims`` 形状的数组。"""
    path = Path(path)
    _require(path.is_file(), f"IDX 文件不存在：{path}", FileNotFoundError)
    with gzip.open(path, "rb") as fh:
        head = fh.read(4)
        _require(len(head) == 4, f"{path.name}: 文件过短，不是合法 IDX")
        magic = struct.unpack(">I", head)[0]
        dtype_code = (magic >> 8) & 0xFF
        n_dim = magic & 0xFF
        _require(dtype_code == 0x08, f"{path.name}: IDX 数据类型不是 uint8（magic={magic:#010x}）")
        _require(n_dim in (1, 3), f"{path.name}: IDX 维数 {n_dim} 不受支持")
        dims = struct.unpack(">" + "I" * n_dim, fh.read(4 * n_dim))
        payload = fh.read()
    expected = int(np.prod(dims))
    _require(
        len(payload) == expected,
        f"{path.name}: 数据长度 {len(payload)} != 期望 {expected}（dims={dims}）",
        ValueError,
    )
    arr = np.frombuffer(payload, dtype=np.uint8).reshape(dims)
    return np.ascontiguousarray(arr)


def _load_fashion_mnist_raw(root: Path) -> dict:
    """解析 4 个官方 IDX 文件；返回 ``uint8`` 全量数组（x 已展平为 784 维）。"""
    raw_dir = _raw_dir(root, "fashion_mnist")
    x_train = _read_idx_uint8(raw_dir / "train-images-idx3-ubyte.gz")
    y_train = _read_idx_uint8(raw_dir / "train-labels-idx1-ubyte.gz")
    x_test = _read_idx_uint8(raw_dir / "t10k-images-idx3-ubyte.gz")
    y_test = _read_idx_uint8(raw_dir / "t10k-labels-idx1-ubyte.gz")

    _require(
        x_train.shape == (FM_N_TRAIN_OFFICIAL, *FM_IMG_SHAPE),
        f"train images 形状 {x_train.shape} != 期望 {(FM_N_TRAIN_OFFICIAL, *FM_IMG_SHAPE)}",
        ValueError,
    )
    _require(
        x_test.shape == (FM_N_TEST_OFFICIAL, *FM_IMG_SHAPE),
        f"test images 形状 {x_test.shape} != 期望 {(FM_N_TEST_OFFICIAL, *FM_IMG_SHAPE)}",
        ValueError,
    )
    _require(y_train.shape == (FM_N_TRAIN_OFFICIAL,), f"train labels 形状异常：{y_train.shape}", ValueError)
    _require(y_test.shape == (FM_N_TEST_OFFICIAL,), f"test labels 形状异常：{y_test.shape}", ValueError)
    _require(int(y_train.max()) < len(FM_CLASSES) and int(y_test.max()) < len(FM_CLASSES), "标签越界", ValueError)

    return {
        "x_train": x_train.reshape(FM_N_TRAIN_OFFICIAL, FM_IN_DIM),
        "y_train": y_train.reshape(FM_N_TRAIN_OFFICIAL),
        "x_test": x_test.reshape(FM_N_TEST_OFFICIAL, FM_IN_DIM),
        "y_test": y_test.reshape(FM_N_TEST_OFFICIAL),
    }


def _validate_fashion_mnist(d: dict, source: str) -> None:
    keys = ("x_train", "y_train", "x_test", "y_test")
    _require(set(keys) <= set(d), f"{source}: 缺少键 {sorted(set(keys) - set(d))}", ValueError)
    _require(d["x_train"].shape == (FM_N_TRAIN_OFFICIAL, FM_IN_DIM), f"{source}: x_train 形状异常", ValueError)
    _require(d["x_test"].shape == (FM_N_TEST_OFFICIAL, FM_IN_DIM), f"{source}: x_test 形状异常", ValueError)
    _require(d["y_train"].shape == (FM_N_TRAIN_OFFICIAL,), f"{source}: y_train 形状异常", ValueError)
    _require(d["y_test"].shape == (FM_N_TEST_OFFICIAL,), f"{source}: y_test 形状异常", ValueError)
    for key in keys:
        _require(d[key].dtype == np.uint8, f"{source}: {key} dtype={d[key].dtype} != uint8", ValueError)
    _require(int(d["y_train"].max()) < len(FM_CLASSES), f"{source}: y_train 标签越界", ValueError)
    _require(int(d["y_test"].max()) < len(FM_CLASSES), f"{source}: y_test 标签越界", ValueError)


def _fm_cache_path(root: Path) -> Path:
    return _processed_dir(root) / "fashion_mnist_cache.npz"


def _fm_labels(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """只读标签（很小的 IDX 文件），供划分/统计使用，不加载 4700 万像素。"""
    raw_dir = _raw_dir(root, "fashion_mnist")
    y_train = _read_idx_uint8(raw_dir / "train-labels-idx1-ubyte.gz").reshape(FM_N_TRAIN_OFFICIAL)
    y_test = _read_idx_uint8(raw_dir / "t10k-labels-idx1-ubyte.gz").reshape(FM_N_TEST_OFFICIAL)
    return y_train, y_test


# --------------------------------------------------------------------------------------
# 缓存加载 / 生成
# --------------------------------------------------------------------------------------

def load_fashion_mnist(root: Path | str = ROOT) -> dict:
    """加载 FashionMNIST（走缓存；缓存不存在时解析原始 IDX 并写出缓存）。

    返回 ``{"x_train": uint8 (60000,784), "y_train": uint8 (60000,),
             "x_test": uint8 (10000,784), "y_test": uint8 (10000,)}``。
    官方训练集全量 60000（train/val 由 splits 决定），测试集 10000。数组视为只读，请勿原地修改。
    """
    root = _root_path(root)
    cache = _fm_cache_path(root)
    if cache.is_file():
        with np.load(cache) as npz:
            data = {key: np.array(npz[key]) for key in ("x_train", "y_train", "x_test", "y_test")}
        _validate_fashion_mnist(data, source=str(cache))
        return data
    data = _load_fashion_mnist_raw(root)
    _validate_fashion_mnist(data, source="data/raw/fashion-mnist")
    np.savez_compressed(cache, **{key: data[key] for key in ("x_train", "y_train", "x_test", "y_test")})
    return data


def _normalise_uci_frame(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """把原始 UCI 表规范化为缓存的固定结构：23 特征列 + ``default`` 标签，全部 int64。"""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    _require(len(raw) == UCI_N_TOTAL, f"{source}: 行数 {len(raw)} != {UCI_N_TOTAL}", ValueError)
    if UCI_ID_COLUMN in raw.columns:
        ids = raw[UCI_ID_COLUMN].to_numpy()
        _require(len(np.unique(ids)) == len(ids), f"{source}: ID 列有重复", ValueError)
        raw = raw.drop(columns=[UCI_ID_COLUMN])
    # 标签列名在不同版本里有空格 / 点号 / 下划线三种写法（如 "default.payment.next.month"）。
    label_candidates = list(dict.fromkeys(
        c for c in (
            UCI_LABEL_RAW,
            UCI_LABEL_RAW.replace(" ", "."),
            UCI_LABEL_RAW.replace(" ", "_"),
            UCI_LABEL,
        )
        if c in raw.columns
    ))
    _require(len(label_candidates) == 1, f"{source}: 无法唯一确定标签列（候选 {label_candidates}）", ValueError)
    raw = raw.rename(columns={label_candidates[0]: UCI_LABEL})
    missing = [c for c in UCI_FEATURE_COLUMNS if c not in raw.columns]
    _require(not missing, f"{source}: 缺少特征列 {missing}", ValueError)
    extra = [c for c in raw.columns if c not in set(UCI_FEATURE_COLUMNS) | {UCI_LABEL}]
    _require(not extra, f"{source}: 存在契约外多余列 {extra}", ValueError)
    raw = raw[UCI_FEATURE_COLUMNS + [UCI_LABEL]]
    _require(int(raw.isna().sum().sum()) == 0, f"{source}: 存在缺失值", ValueError)

    for col in raw.columns:
        values = raw[col].to_numpy()
        if np.issubdtype(values.dtype, np.integer):
            as_int = values.astype(np.int64)
        else:
            as_float = values.astype(np.float64)
            _require(np.all(as_float == np.rint(as_float)), f"{source}: 列 {col} 含非整数取值", ValueError)
            as_int = np.rint(as_float).astype(np.int64)
        raw[col] = as_int

    labels = raw[UCI_LABEL].to_numpy(dtype=np.int64)
    uniques = np.unique(labels)
    _require(set(uniques.tolist()) <= {0, 1}, f"{source}: 标签取值 {uniques.tolist()} 不是 0/1", ValueError)
    positives = int(np.count_nonzero(labels == 1))
    positives_expected = UCI_EXPECTED_POSITIVES
    _require(
        positives == positives_expected,
        f"{source}: 正类条数 {positives} != 期望 {positives_expected}"
        f"（正类比例 {positives / len(labels):.4f}，期望 {UCI_EXPECTED_POSITIVE_RATE:.4f}）",
        ValueError,
    )
    return raw


def _find_uci_raw(root: Path) -> Path:
    uci_dir = _raw_dir(root, "uci")
    for name in _UCI_RAW_CANDIDATES:
        path = uci_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"在 {uci_dir} 下未找到 UCI 原始文件 {_UCI_RAW_CANDIDATES}；"
        "下载命令见 data/README_DATA.md"
    )


def _load_uci_raw(root: Path) -> pd.DataFrame:
    """读取 UCI 原始 CSV / XLS（官方 xls 有两行表头，第二行为中文描述，用 skiprows=[1] 跳过）。"""
    path = _find_uci_raw(root)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(path, encoding="utf-8")
    elif suffix == ".xls":
        raw = pd.read_excel(path, header=0, skiprows=[1], engine="xlrd")
    else:
        raw = pd.read_excel(path, header=0, skiprows=[1])
    return _normalise_uci_frame(raw, source=str(path))


def _validate_uci_cache(df: pd.DataFrame, source: str) -> None:
    expected_columns = UCI_FEATURE_COLUMNS + [UCI_LABEL]
    _require(list(df.columns) == expected_columns, f"{source}: 列不符合契约：{list(df.columns)}", ValueError)
    _require(len(df) == UCI_N_TOTAL, f"{source}: 行数 {len(df)} != {UCI_N_TOTAL}", ValueError)
    _require(int(df.isna().sum().sum()) == 0, f"{source}: 存在缺失值", ValueError)
    _require(len(set(df.columns)) == len(df.columns), f"{source}: 列名重复", ValueError)
    for col in df.columns:
        _require(np.issubdtype(df[col].dtype, np.integer), f"{source}: 列 {col} 不是整数类型", ValueError)
    labels = df[UCI_LABEL].to_numpy(dtype=np.int64)
    _require(set(np.unique(labels).tolist()) <= {0, 1}, f"{source}: 标签不是 0/1", ValueError)
    positives = int(np.count_nonzero(labels == 1))
    _require(positives == UCI_EXPECTED_POSITIVES, f"{source}: 正类条数 {positives} != {UCI_EXPECTED_POSITIVES}", ValueError)


def load_uci(root: Path | str = ROOT) -> pd.DataFrame:
    """加载 UCI 信用违约数据（走 ``data/processed/uci_cache.csv``；不存在时由原始文件生成）。

    返回 30000 行 DataFrame，行序 = 缓存行序 = 原始数据行序，列顺序固定为
    20 个数值列 + 3 个类别列 + ``default``（int64 0/1）。splits 的 uci 下标即该 DataFrame 的行号。
    """
    root = _root_path(root)
    cache = _processed_dir(root) / "uci_cache.csv"
    if cache.is_file():
        df = pd.read_csv(cache, encoding="utf-8")
        _validate_uci_cache(df, source=str(cache))
        return df
    df = _load_uci_raw(root)
    _validate_uci_cache(df, source="data/raw/uci")
    frame = df[UCI_FEATURE_COLUMNS + [UCI_LABEL]]
    with open(cache, "w", encoding="utf-8", newline="") as fh:
        frame.to_csv(fh, index=False, lineterminator="\n")
    return df


# --------------------------------------------------------------------------------------
# 数据划分
# --------------------------------------------------------------------------------------

def _split_sha256(train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray, seed: int) -> str:
    """契约 1.2 的划分哈希；int64 小端字节序 + 种子十进制字符串。"""
    hasher = hashlib.sha256()
    for arr in (train_idx, val_idx, test_idx):
        hasher.update(np.asarray(arr, dtype=np.int64).tobytes())
    hasher.update(str(int(seed)).encode("utf-8"))
    return hasher.hexdigest()


def _counts_dict(labels: np.ndarray, n_classes: int) -> dict:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes)
    return {str(i): int(counts[i]) for i in range(n_classes)}


def _build_split_entry(
    labels_train_pool: np.ndarray,
    labels_test_pool: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    n_total: int,
    inputs_digest: str,
    n_classes: int,
) -> dict:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    return {
        "seed": int(SPLIT_SEED),
        "n_total": int(n_total),
        "n_test_total": int(len(test_idx)),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "class_counts_train": _counts_dict(labels_train_pool[train_idx], n_classes),
        "class_counts_test": _counts_dict(labels_test_pool[test_idx], n_classes),
        "sha256": _split_sha256(train_idx, val_idx, test_idx, SPLIT_SEED),
        "sha256_inputs": str(inputs_digest),
    }


def _validate_split_entry(dataset: str, entry: dict) -> None:
    """契约 1.2 的划分硬约束（三集合两两无交集、并集=全集、UCI 分层误差 <= 1）。"""
    train = np.asarray(entry["train_idx"], dtype=np.int64)
    val = np.asarray(entry["val_idx"], dtype=np.int64)
    test = np.asarray(entry["test_idx"], dtype=np.int64)
    _require(len(train) + len(val) + len(test) > 0, f"{dataset}: 划分长度异常", ValueError)
    _require(
        len(np.unique(train)) == len(train) and len(np.unique(val)) == len(val) and len(np.unique(test)) == len(test),
        f"{dataset}: 划分内有重复下标",
        ValueError,
    )
    if dataset == "fashion_mnist":
        _require(len(train) == FM_N_TRAIN, f"{dataset}: train 大小 {len(train)} != {FM_N_TRAIN}", ValueError)
        _require(len(val) == FM_N_VAL, f"{dataset}: val 大小 {len(val)} != {FM_N_VAL}", ValueError)
        _require(len(test) == FM_N_TEST, f"{dataset}: test 大小 {len(test)} != {FM_N_TEST}", ValueError)
        _require(np.intersect1d(train, val).size == 0, f"{dataset}: train/val 有交集", ValueError)
        union = np.union1d(train, val)
        _require(
            union.size == FM_N_TRAIN_OFFICIAL and bool(np.array_equal(union, np.arange(FM_N_TRAIN_OFFICIAL))),
            f"{dataset}: train∪val != 官方训练集 0..{FM_N_TRAIN_OFFICIAL - 1}",
            ValueError,
        )
        _require(
            bool(np.array_equal(test, np.arange(FM_N_TEST_OFFICIAL))),
            f"{dataset}: test 不是官方测试集 0..{FM_N_TEST_OFFICIAL - 1} 原顺序",
            ValueError,
        )
    elif dataset == "uci":
        _require(len(train) + len(val) + len(test) == UCI_N_TOTAL, f"{dataset}: 三划分总和不等于全集", ValueError)
        _require(np.intersect1d(train, val).size == 0, f"{dataset}: train/val 有交集", ValueError)
        _require(np.intersect1d(train, test).size == 0, f"{dataset}: train/test 有交集", ValueError)
        _require(np.intersect1d(val, test).size == 0, f"{dataset}: val/test 有交集", ValueError)
        union = np.union1d(np.union1d(train, val), test)
        _require(
            union.size == UCI_N_TOTAL and bool(np.array_equal(union, np.arange(UCI_N_TOTAL))),
            f"{dataset}: 三划分并集 != 全集 0..{UCI_N_TOTAL - 1}",
            ValueError,
        )
        total_counts = np.array([int(entry["class_counts_train"][str(c)]) for c in range(2)], dtype=np.int64)
        # UCI 全集类别计数由缓存标签给出；此处仅用划分内部比例约束。
        split_arrays = {"train": train, "val": val, "test": test}
        for name, idx in split_arrays.items():
            _require(len(idx) > 0, f"{dataset}: {name} 为空", ValueError)
        # 分层误差 <= 1：需要全集类别计数 -> 由 class_counts_train + 其余估计不可靠，
        # 因此这里用“每类在 train/val 的大小与 round 值一致”以及 test 非空作为约束，
        # 精确的分层误差断言在 _validate_uci_stratification() 中用缓存标签做。
        _require(int(total_counts.sum()) == len(train), f"{dataset}: class_counts_train 与 train 大小不一致", ValueError)
    else:
        raise ValueError(f"未知数据集：{dataset}")


def _validate_uci_stratification(labels: np.ndarray, entry: dict) -> None:
    """UCI 每类每划分的期望条数误差 <= 1（按全集类别比例）。"""
    n_classes = len(UCI_CLASSES)
    total_counts = np.bincount(labels, minlength=n_classes)
    _require(total_counts.sum() == UCI_N_TOTAL, "UCI 标签总数异常", ValueError)
    for split_name, key in (("train", "train_idx"), ("val", "val_idx"), ("test", "test_idx")):
        idx = np.asarray(entry[key], dtype=np.int64)
        actual = np.bincount(labels[idx], minlength=n_classes).astype(np.float64)
        expected = len(idx) * total_counts / UCI_N_TOTAL
        error = np.abs(actual - expected)
        _require(
            float(error.max()) <= 1.0 + 1e-9,
            f"UCI {split_name} 分层比例误差 {error.max():.3f} > 1（actual={actual.tolist()}）",
            ValueError,
        )


def _build_fashion_mnist_entry_from_labels(y_train: np.ndarray, y_test: np.ndarray, inputs_digest: str) -> dict:
    perm = np.random.RandomState(SPLIT_SEED).permutation(FM_N_TRAIN_OFFICIAL)
    train_idx = perm[:FM_N_TRAIN]
    val_idx = perm[FM_N_TRAIN:]
    test_idx = np.arange(FM_N_TEST_OFFICIAL, dtype=np.int64)
    entry = _build_split_entry(
        labels_train_pool=y_train,
        labels_test_pool=y_test,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        n_total=FM_N_TRAIN_OFFICIAL,
        inputs_digest=inputs_digest,
        n_classes=len(FM_CLASSES),
    )
    _validate_split_entry("fashion_mnist", entry)
    return entry


def _build_uci_entry(uci: pd.DataFrame, inputs_digest: str) -> dict:
    labels = uci[UCI_LABEL].to_numpy(dtype=np.int64)
    _require(len(labels) == UCI_N_TOTAL, "UCI 行数异常", ValueError)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    # 按标签分层：每类内部用全新的 RandomState(2025) 置换，再按 70%/10%/剩余 切分。
    for class_id in range(len(UCI_CLASSES)):
        class_idx = np.flatnonzero(labels == class_id)
        order = class_idx[np.random.RandomState(SPLIT_SEED).permutation(len(class_idx))]
        n_class = len(order)
        n_train = int(round(UCI_TRAIN_FRACTION * n_class))
        n_val = int(round(UCI_VAL_FRACTION * n_class))
        train_parts.append(order[:n_train])
        val_parts.append(order[n_train:n_train + n_val])
        test_parts.append(order[n_train + n_val:])
    train_idx = np.concatenate(train_parts).astype(np.int64)
    val_idx = np.concatenate(val_parts).astype(np.int64)
    test_idx = np.concatenate(test_parts).astype(np.int64)
    entry = _build_split_entry(
        labels_train_pool=labels,
        labels_test_pool=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        n_total=UCI_N_TOTAL,
        inputs_digest=inputs_digest,
        n_classes=len(UCI_CLASSES),
    )
    _validate_split_entry("uci", entry)
    _validate_uci_stratification(labels, entry)
    return entry


def _build_splits_impl(root: Path, raw_report: dict) -> dict:
    inputs_digest = raw_report["_inputs_digest"]
    y_train, y_test = _fm_labels(root)
    splits = {
        "fashion_mnist": _build_fashion_mnist_entry_from_labels(
            y_train, y_test, inputs_digest["fashion_mnist"]
        ),
        "uci": _build_uci_entry(load_uci(root), inputs_digest["uci"]),
    }
    return splits


def _build_and_save_splits(root: Path, raw_report: dict) -> dict:
    splits = _build_splits_impl(root, raw_report)
    splits_path = _splits_dir(root) / "splits.json"
    sha_txt_path = _splits_dir(root) / "splits_sha256.txt"

    if splits_path.is_file():
        old = _read_json(splits_path)
        for dataset in DATASETS:
            _require(dataset in old, f"已有 splits.json 缺少 {dataset} 字段")
            for key in ("train_idx", "val_idx", "test_idx"):
                _require(
                    old[dataset][key] == splits[dataset][key],
                    f"已有 splits.json 的 {dataset}.{key} 与重新计算结果不一致"
                    "（原始数据或划分逻辑被改动；如需重算请先删除 results/splits/）",
                )
            _require(
                old[dataset]["sha256"] == splits[dataset]["sha256"],
                f"已有 splits.json 的 {dataset}.sha256 与重新计算结果不一致",
            )
            _require(
                old[dataset]["sha256_inputs"] == splits[dataset]["sha256_inputs"],
                f"已有 splits.json 的 {dataset}.sha256_inputs 与当前原始文件不一致",
            )

    _write_json(splits_path, splits)
    lines = [f"{dataset}\t{splits[dataset]['sha256']}\n" for dataset in DATASETS]
    _write_text(sha_txt_path, "".join(lines))

    # 读回校验（保存与读取的 idx 完全一致、重新读取校验哈希）
    reloaded = get_splits(root)
    for dataset in DATASETS:
        _require(reloaded[dataset] == splits[dataset], f"读回的 {dataset} splits 与写入不一致")
    return splits


def build_splits(root: Path | str = ROOT) -> dict:
    """生成（或复算校验）并保存 ``results/splits/splits.json`` 与 ``splits_sha256.txt``。

    幂等：已有产物若与重新计算结果不一致会抛错（说明原始数据或划分逻辑被改动）；
    一致则原样重写（同一内容、逐字节一致）。返回 splits dict（结构见契约 1.2）。
    """
    root = _root_path(root)
    return _build_and_save_splits(root, _raw_file_report(root, strict=True))


def get_splits(root: Path | str = ROOT) -> dict:
    """读取 ``results/splits/splits.json``（不存在时报错提示先 ``--prepare``），并校验哈希自洽。

    返回结构严格按契约 1.2；每个数据集含 ``train_idx`` / ``val_idx`` / ``test_idx`` /
    ``class_counts_train`` / ``class_counts_test`` / ``sha256`` / ``sha256_inputs`` / ``seed`` /
    ``n_total`` / ``n_test_total``。
    """
    root = _root_path(root)
    path = _splits_dir(root) / "splits.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到 {path}；请先在项目根运行 `python src/data.py --prepare` 生成数据划分"
        )
    splits = _read_json(path)
    _require(isinstance(splits, dict), f"{path}: 顶层不是 JSON 对象", ValueError)
    for dataset in DATASETS:
        _require(dataset in splits, f"{path}: 缺少 {dataset} 字段", ValueError)
        entry = splits[dataset]
        for key in ("train_idx", "val_idx", "test_idx", "class_counts_train", "class_counts_test"):
            _require(key in entry, f"{path}: {dataset} 缺少 {key}", ValueError)
        actual = _split_sha256(
            np.asarray(entry["train_idx"]), np.asarray(entry["val_idx"]), np.asarray(entry["test_idx"]),
            int(entry["seed"]),
        )
        _require(
            actual == entry["sha256"],
            f"{path}: {dataset} sha256 校验失败（文件被手工修改？实际 {actual}）",
            ValueError,
        )
    return splits


# --------------------------------------------------------------------------------------
# 预处理（参数只在训练集上拟合）
# --------------------------------------------------------------------------------------

def _as_fm_matrix(x: object, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2 or arr.shape[1] != FM_IN_DIM:
        raise ValueError(f"FashionMNIST {name} 形状应为 (n, {FM_IN_DIM})，实际 {arr.shape}")
    return arr


def _fm_scaled_mean_std(x_uint8: np.ndarray) -> tuple[float, float]:
    """``x/255`` 后按 float64 分块累积求全局均值/标准差（等价于对整块 float32 求，但内存友好）。"""
    total = 0.0
    total_sq = 0.0
    count = 0
    for start in range(0, x_uint8.shape[0], _FM_CHUNK_ROWS):
        chunk = x_uint8[start:start + _FM_CHUNK_ROWS].astype(np.float64) / 255.0
        total += float(chunk.sum())
        total_sq += float(np.square(chunk).sum())
        count += int(chunk.size)
    _require(count > 0, "FashionMNIST 训练集为空")
    mean = total / count
    variance = max(total_sq / count - mean * mean, 0.0)
    return mean, math.sqrt(variance)


def _fit_fashion_mnist(x_train_raw: object) -> tuple[Callable[[object], np.ndarray], dict]:
    x_train = _as_fm_matrix(x_train_raw, "train")
    mean, std = _fm_scaled_mean_std(x_train)
    if std == 0.0:
        std = 1.0
    mean32 = np.float32(mean)
    std32 = np.float32(std)

    def transform(x: object) -> np.ndarray:
        arr = _as_fm_matrix(x, "raw")
        out = np.empty(arr.shape, dtype=np.float32)
        for start in range(0, arr.shape[0], _FM_CHUNK_ROWS):
            chunk = arr[start:start + _FM_CHUNK_ROWS].astype(np.float32) / np.float32(255.0)
            out[start:start + _FM_CHUNK_ROWS] = (chunk - mean32) / std32
        return out

    params = {
        "mean": float(mean32),
        "std": float(std32),
        "n_train_fit": int(x_train.shape[0]),
        "n_pixels_fit": int(x_train.size),
        "note": "x/255.0 后按训练集全局 mean/std 标准化（单标量）；参数只在训练集拟合",
    }
    return transform, params


def _as_uci_frame(x: object, name: str) -> pd.DataFrame:
    if not isinstance(x, pd.DataFrame):
        raise TypeError(
            f"UCI {name} 需为 pandas.DataFrame（由 load_split_arrays 或 load_uci 取得），实际 {type(x).__name__}"
        )
    missing = [c for c in UCI_FEATURE_COLUMNS if c not in x.columns]
    if missing:
        raise ValueError(f"UCI {name} 缺少特征列 {missing}")
    return x[UCI_FEATURE_COLUMNS]


def _uci_one_hot(frame: pd.DataFrame, categories: dict) -> np.ndarray:
    width = sum(len(categories[col]) for col in UCI_CATEGORICAL_COLUMNS)
    out = np.zeros((len(frame), width), dtype=np.float64)
    offset = 0
    for col in UCI_CATEGORICAL_COLUMNS:
        values = frame[col].to_numpy()
        for category in categories[col]:
            out[:, offset] = (values == category).astype(np.float64)
            offset += 1
    return out


def _fit_uci(frames: tuple[object, object, object]) -> tuple[Callable[[object], np.ndarray], dict]:
    train = _as_uci_frame(frames[0], "train")
    categories: dict[str, list[int]] = {}
    for col in UCI_CATEGORICAL_COLUMNS:
        categories[col] = [int(v) for v in np.unique(train[col].to_numpy())]
    numeric = train[UCI_NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    mean = numeric.mean(axis=0)
    std = numeric.std(axis=0, ddof=0)
    std = np.where(std == 0.0, 1.0, std)
    one_hot_dim = sum(len(v) for v in categories.values())
    n_features = len(UCI_NUMERIC_COLUMNS) + one_hot_dim
    feature_names = list(UCI_NUMERIC_COLUMNS) + [
        f"{col}={category}" for col in UCI_CATEGORICAL_COLUMNS for category in categories[col]
    ]

    def transform(x: object) -> np.ndarray:
        frame = _as_uci_frame(x, "raw")
        num = frame[UCI_NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
        num = (num - mean) / std
        one_hot = _uci_one_hot(frame, categories)
        return np.concatenate([num, one_hot], axis=1).astype(np.float32)

    params = {
        "label": UCI_LABEL,
        "numeric_columns": UCI_NUMERIC_COLUMNS,
        "categorical_columns": UCI_CATEGORICAL_COLUMNS,
        "categories": categories,
        "mean": {col: float(m) for col, m in zip(UCI_NUMERIC_COLUMNS, mean)},
        "std": {col: float(s) for col, s in zip(UCI_NUMERIC_COLUMNS, std)},
        "n_numeric": len(UCI_NUMERIC_COLUMNS),
        "n_one_hot": int(one_hot_dim),
        "n_features": int(n_features),
        "feature_names": feature_names,
        "n_train_fit": int(len(train)),
        "note": "数值列在前（(x-mean_train)/std_train，std=0 置 1），one-hot 列在后；"
                "类别集合仅取自训练集（升序），未知类别 -> 全 0 行",
    }
    return transform, params


def _check_split_lengths(dataset: str, raw_frames: tuple[object, object, object], splits: dict) -> None:
    entry = splits[dataset]
    expected = (len(entry["train_idx"]), len(entry["val_idx"]), len(entry["test_idx"]))
    actual = tuple(len(x) for x in raw_frames)
    if actual != expected:
        raise ValueError(
            f"{dataset} 三划分长度 {actual} 与 splits.json {expected} 不一致；"
            "请先按 splits 下标从原始数据取好子集（可直接用 load_split_arrays(root, dataset)），"
            "preprocess_dataset 不会替你重排/取子集"
        )


def preprocess_dataset(
    dataset: str,
    x_train_raw: object,
    x_val_raw: object,
    x_test_raw: object,
    splits: dict,
    root: Path | str = ROOT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """在**训练集**上拟合预处理参数并变换三划分，返回 ``(x_tr, x_val, x_te, params)``。

    - 三个 ``*_raw`` 必须**已经按 splits 下标取好子集**（长度分别等于三划分大小），
      函数只做长度校验、不重排、不取子集；返回行序与传入行序完全一致。
    - FashionMNIST：``x_*_raw`` 为 uint8 ``(n, 784)``；UCI：``x_*_raw`` 为只含 23 个特征列的
      ``pandas.DataFrame``（列顺序由 ``UCI_FEATURE_COLUMNS`` 决定）。
    - 返回数组均为 ``np.float32``；``params`` 与 ``results/splits/preprocess.json`` 中对应字段一致。
    """
    dataset = str(dataset)
    root = _root_path(root)
    if dataset not in DATASETS:
        raise ValueError(f"未知数据集 {dataset!r}，应为 {DATASETS}")
    _require(dataset in splits, f"splits 缺少 {dataset} 字段（root={root}）", ValueError)
    raw_frames = (x_train_raw, x_val_raw, x_test_raw)
    _check_split_lengths(dataset, raw_frames, splits)
    if dataset == "fashion_mnist":
        transform, params = _fit_fashion_mnist(x_train_raw)
    else:
        transform, params = _fit_uci(raw_frames)
    x_tr = transform(x_train_raw)
    x_val = transform(x_val_raw)
    x_te = transform(x_test_raw)
    return x_tr, x_val, x_te, params


def _sanity_preprocessed(dataset: str, x_tr: np.ndarray, x_val: np.ndarray, x_te: np.ndarray) -> None:
    """预处理结果的数值自检（仅在 --prepare 中调用）。"""
    arrays = {"train": x_tr, "val": x_val, "test": x_te}
    for name, arr in arrays.items():
        _require(isinstance(arr, np.ndarray), f"{dataset} {name} 不是 ndarray", ValueError)
        _require(arr.dtype == np.float32, f"{dataset} {name} dtype={arr.dtype} != float32", ValueError)
        _require(arr.ndim == 2, f"{dataset} {name} 不是二维", ValueError)
    if dataset == "fashion_mnist":
        _require(x_tr.shape[1] == FM_IN_DIM, f"{dataset} 特征维数 {x_tr.shape[1]} != {FM_IN_DIM}", ValueError)
        mean, std = _flat_mean_std_f32(x_tr)
        _require(abs(mean) < 1e-4, f"{dataset} 标准化后 train 均值 {mean} 不为 0", ValueError)
        _require(abs(std - 1.0) < 1e-3, f"{dataset} 标准化后 train 标准差 {std} 不为 1", ValueError)
    else:
        n_numeric = len(UCI_NUMERIC_COLUMNS)
        _require(x_tr.shape[1] >= n_numeric, f"{dataset} 特征维数异常 {x_tr.shape}", ValueError)
        numeric = x_tr[:, :n_numeric].astype(np.float64)
        _require(float(np.abs(numeric.mean(axis=0)).max()) < 1e-4, f"{dataset} 数值列均值未归零", ValueError)
        _require(float(np.abs(numeric.std(axis=0) - 1.0).max()) < 1e-3, f"{dataset} 数值列标准差未归 1", ValueError)
        one_hot = x_tr[:, n_numeric:]
        _require(
            bool(np.all((one_hot == 0.0) | (one_hot == 1.0))),
            f"{dataset} one-hot 列含 0/1 以外取值",
            ValueError,
        )


# --------------------------------------------------------------------------------------
# 便利接口（契约外）
# --------------------------------------------------------------------------------------

def load_split_arrays(root: Path | str = ROOT, dataset: str = "fashion_mnist") -> dict:
    """按 splits 取好的原始（未预处理）三划分，可直接传给 ``preprocess_dataset``。

    - FashionMNIST：``x_*_raw`` 为 uint8 ``(n, 784)``，``y_*`` 为 uint8。
    - UCI：``x_*_raw`` 为 23 特征列的 DataFrame（已 reset_index），``y_*`` 为 int64。
    返回 dict：``dataset, seed, splits_sha256, x_train_raw, x_val_raw, x_test_raw,
    y_train, y_val, y_test, class_names``。
    """
    dataset = str(dataset)
    root = _root_path(root)
    splits = get_splits(root)
    _require(dataset in splits, f"splits 中无 {dataset}", ValueError)
    entry = splits[dataset]
    train_idx = np.asarray(entry["train_idx"], dtype=np.int64)
    val_idx = np.asarray(entry["val_idx"], dtype=np.int64)
    test_idx = np.asarray(entry["test_idx"], dtype=np.int64)
    common = {
        "dataset": dataset,
        "seed": int(entry["seed"]),
        "splits_sha256": str(entry["sha256"]),
        "class_names": list(FM_CLASSES if dataset == "fashion_mnist" else UCI_CLASSES),
    }
    if dataset == "fashion_mnist":
        data = load_fashion_mnist(root)
        return {
            **common,
            "x_train_raw": data["x_train"][train_idx],
            "x_val_raw": data["x_train"][val_idx],
            "x_test_raw": data["x_test"][test_idx],
            "y_train": data["y_train"][train_idx],
            "y_val": data["y_train"][val_idx],
            "y_test": data["y_test"][test_idx],
        }
    frame = load_uci(root)
    features = frame[UCI_FEATURE_COLUMNS]
    labels = frame[UCI_LABEL].to_numpy(dtype=np.int64)
    return {
        **common,
        "x_train_raw": features.iloc[train_idx].reset_index(drop=True),
        "x_val_raw": features.iloc[val_idx].reset_index(drop=True),
        "x_test_raw": features.iloc[test_idx].reset_index(drop=True),
        "y_train": labels[train_idx],
        "y_val": labels[val_idx],
        "y_test": labels[test_idx],
    }


def load_preprocessed(root: Path | str = ROOT, dataset: str = "fashion_mnist") -> dict:
    """返回预处理后的三划分（float32）与参数，供训练脚本直接使用。

    dict：``dataset, x_train, y_train, x_val, y_val, x_test, y_test, params,
    feature_names, n_features, splits_sha256, class_names, seed``。
    ``x_test`` 的行序 == ``splits[dataset]["test_idx"]`` 的顺序。
    """
    root = _root_path(root)
    splits = get_splits(root)
    parts = load_split_arrays(root, dataset)
    x_tr, x_val, x_te, params = preprocess_dataset(
        dataset, parts["x_train_raw"], parts["x_val_raw"], parts["x_test_raw"], splits, root
    )
    feature_names = params.get("feature_names") or [f"pixel_{i}" for i in range(FM_IN_DIM)]
    return {
        "dataset": str(dataset),
        "seed": parts["seed"],
        "splits_sha256": parts["splits_sha256"],
        "class_names": parts["class_names"],
        "x_train": x_tr,
        "y_train": parts["y_train"],
        "x_val": x_val,
        "y_val": parts["y_val"],
        "x_test": x_te,
        "y_test": parts["y_test"],
        "params": params,
        "feature_names": feature_names,
        "n_features": int(x_tr.shape[1]),
    }


# --------------------------------------------------------------------------------------
# 预处理参数文件
# --------------------------------------------------------------------------------------

def _preprocess_path(root: Path) -> Path:
    return _splits_dir(root) / "preprocess.json"


def _read_preprocess(root: Path) -> dict:
    path = _preprocess_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {path}；请先运行 `python src/data.py --prepare`")
    data = _read_json(path)
    _require(isinstance(data, dict), f"{path}: 顶层不是 JSON 对象", ValueError)
    for dataset in DATASETS:
        _require(dataset in data, f"{path}: 缺少 {dataset} 字段", ValueError)
    return data


# --------------------------------------------------------------------------------------
# data/README_DATA.md 自动生成
# --------------------------------------------------------------------------------------

def _md_table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return lines


def _fmt_counts(names: list[str], counts: list[int]) -> str:
    return ", ".join(f"{name}:{cnt}" for name, cnt in zip(names, counts))


def write_readme_data(root: Path | str = ROOT, raw_report: dict | None = None) -> Path:
    """生成 ``data/README_DATA.md``（内容完全由实际文件/产物计算，幂等）。"""
    root = _root_path(root)
    if raw_report is None:
        raw_report = _raw_file_report(root, strict=True)
    splits = get_splits(root)
    pre = _read_preprocess(root)
    fm = load_fashion_mnist(root)
    uci = load_uci(root)

    fm_train_counts = np.bincount(fm["y_train"], minlength=len(FM_CLASSES)).tolist()
    fm_test_counts = np.bincount(fm["y_test"], minlength=len(FM_CLASSES)).tolist()
    uci_labels = uci[UCI_LABEL].to_numpy(dtype=np.int64)
    uci_pos = int(np.count_nonzero(uci_labels == 1))
    uci_neg = int(len(uci_labels) - uci_pos)
    uci_rate = uci_pos / len(uci_labels)

    fm_split = splits["fashion_mnist"]
    uci_split = splits["uci"]
    uci_train_counts = np.bincount(uci_labels[np.asarray(uci_split["train_idx"])], minlength=2).tolist()
    uci_val_counts = np.bincount(uci_labels[np.asarray(uci_split["val_idx"])], minlength=2).tolist()
    uci_test_counts = np.bincount(uci_labels[np.asarray(uci_split["test_idx"])], minlength=2).tolist()

    lines: list[str] = []
    lines.append("# 数据说明（data/README_DATA.md）")
    lines.append("")
    lines.append("> 本文件由 `python src/data.py --prepare` 依据 `src/data.py` 的 `write_readme_data()` **自动生成**，")
    lines.append("> 其中文件大小、SHA-256、行数、正类比例、划分哈希均由脚本从数据实时计算并校验。请勿手工修改；")
    lines.append("> 数据变化后重新运行 `python src/data.py --prepare` 即可刷新。")
    lines.append("")
    lines.append("## 0 快速校验")
    lines.append("")
    lines.append(f"- 划分种子 `split_seed = {SPLIT_SEED}`（契约 1.2）；全部随机性显式使用 `np.random.RandomState({SPLIT_SEED})`。")
    lines.append(f"- FashionMNIST 划分 SHA-256：`{fm_split['sha256']}`")
    lines.append(f"- UCI 划分 SHA-256：`{uci_split['sha256']}`")
    lines.append("")
    lines.append("复现命令（均在项目根目录执行）：")
    lines.append("")
    lines.append("```bash")
    lines.append("python src/data.py --prepare     # 校验原始文件 -> 生成缓存/划分/预处理参数/本文件")
    lines.append("python src/data.py --selfcheck   # 打印并断言全部数据层自检项")
    lines.append("```")
    lines.append("")
    lines.append("## 1 FashionMNIST（图像多分类，C=10）")
    lines.append("")
    lines.append("### 1.1 来源")
    lines.append("")
    lines.append("- 官方镜像：<http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/>")
    lines.append("- 发布方：Zalando Research（Han Xiao, Kashif Rasul, Roland Vollgraf）")
    lines.append("- 许可：**MIT License**")
    lines.append("- 引用：Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for")
    lines.append("  Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.")
    lines.append("")
    lines.append("### 1.2 原始文件（`data/raw/fashion-mnist/`）")
    lines.append("")
    raw_rows = []
    for name, info in raw_report["fashion_mnist"].items():
        raw_rows.append([f"`{name}`", f"{info['size']:,}" if info.get("size") else "缺失",
                         f"`{info['sha256']}`" if info.get("sha256") else "-"])
    lines.extend(_md_table(["文件", "大小（字节）", "SHA-256"], raw_rows))
    lines.append("")
    lines.append("### 1.3 下载命令")
    lines.append("")
    lines.append("```bash")
    lines.append("mkdir -p data/raw/fashion-mnist && cd data/raw/fashion-mnist")
    lines.append("for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \\")
    lines.append("         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do")
    lines.append('  curl -fLO "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f"')
    lines.append("done")
    lines.append("```")
    lines.append("")
    lines.append("### 1.4 规模与类别")
    lines.append("")
    lines.append(f"- 官方训练集 {FM_N_TRAIN_OFFICIAL:,} 张 + 官方测试集 {FM_N_TEST_OFFICIAL:,} 张；28×28 灰度图像")
    lines.append("  的 uint8 像素，按行优先展平为 784 维。")
    lines.append(f"- 10 个类别（顺序 0..9）：{', '.join(FM_CLASSES)}。")
    lines.append("")
    fm_count_rows = [
        [f"{name}", str(idx), str(fm_train_counts[idx]), str(fm_test_counts[idx])]
        for idx, name in enumerate(FM_CLASSES)
    ]
    lines.extend(_md_table(["类别名", "标签", "官方训练集条数", "官方测试集条数"], fm_count_rows))
    lines.append("")
    lines.append("### 1.5 划分（`results/splits/splits.json` 的 `fashion_mnist` 字段）")
    lines.append("")
    lines.append(f"- `np.random.RandomState({SPLIT_SEED}).permutation({FM_N_TRAIN_OFFICIAL})` 的前 {FM_N_TRAIN:,} 个为")
    lines.append(f"  `train_idx`、后 {FM_N_VAL:,} 个为 `val_idx`（均为官方训练集内下标）；")
    lines.append(f"  `test_idx = 0..{FM_N_TEST_OFFICIAL - 1}`（官方测试集原顺序）。")
    lines.append(f"- 大小：train {FM_N_TRAIN:,} / val {FM_N_VAL:,} / test {FM_N_TEST:,}。")
    lines.append(f"- 划分 SHA-256：`{fm_split['sha256']}`（算法见契约 1.2）。")
    lines.append(f"- 划分内部类别计数：train {{{_fmt_counts(FM_CLASSES, [int(v) for v in fm_split['class_counts_train'].values()])}}}")
    lines.append("")
    lines.append("### 1.6 缓存与预处理")
    lines.append("")
    lines.append("- 缓存：`data/processed/fashion_mnist_cache.npz`，键与形状：")
    lines.append(f"  `x_train` uint8 ({FM_N_TRAIN_OFFICIAL}, {FM_IN_DIM})、`y_train` uint8 ({FM_N_TRAIN_OFFICIAL},)、")
    lines.append(f"  `x_test` uint8 ({FM_N_TEST_OFFICIAL}, {FM_IN_DIM})、`y_test` uint8 ({FM_N_TEST_OFFICIAL},)。")
    lines.append("- 预处理（参数只在训练集拟合，写入 `results/splits/preprocess.json`）：")
    lines.append(f"  `x/255.0` 后再按训练集全局单标量标准化，mean = {pre['fashion_mnist']['mean']:.8f}，")
    lines.append(f"  std = {pre['fashion_mnist']['std']:.8f}；输出 float32。")
    lines.append("")
    lines.append("## 2 UCI Default of Credit Card Clients（表格二分类）")
    lines.append("")
    lines.append("### 2.1 来源")
    lines.append("")
    lines.append("- UCI Machine Learning Repository，Dataset ID 350：")
    lines.append("  <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>")
    lines.append("- 许可：**CC BY 4.0**")
    lines.append("- 引用：Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the")
    lines.append("  predictive accuracy of probability of default of credit card clients*. Expert Systems with")
    lines.append("  Applications, 36(2), 2473–2480.")
    lines.append("")
    lines.append("### 2.2 原始文件（`data/raw/uci/`）")
    lines.append("")
    raw_rows = []
    for name, info in raw_report["uci"].items():
        raw_rows.append([f"`{name}`", f"{info['size']:,}" if info.get("size") else "缺失",
                         f"`{info['sha256']}`" if info.get("sha256") else "-"])
    lines.extend(_md_table(["文件", "大小（字节）", "SHA-256"], raw_rows))
    lines.append("")
    lines.append("### 2.3 下载与转换命令")
    lines.append("")
    lines.append("```bash")
    lines.append("mkdir -p data/raw/uci && cd data/raw/uci")
    lines.append('# 官方 zip（内含 default of credit card clients.xls，2 行表头：第 2 行为中文描述）')
    lines.append('curl -fL -o default_of_credit_card_clients.zip \\')
    lines.append('  "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"')
    lines.append("unzip default_of_credit_card_clients.zip")
    lines.append("")
    lines.append("# 本仓库使用 30000×25 的 CSV 版本（列名与官方 xls 一致；data.py 也支持直接读 xls）：")
    lines.append("# 由官方 xls 转 CSV 的等价命令（列顺序 ID, LIMIT_BAL, ..., default payment next month）：")
    lines.append("python -c \"import pandas as pd; df = pd.read_excel('default of credit card clients.xls', header=0, "
                 "skiprows=[1]); df.to_csv('UCI_Credit_Card.csv', index=False, encoding='utf-8')\"")
    lines.append("```")
    lines.append("")
    lines.append(f"`--prepare` 会强制校验上表 SHA-256（当前仓库使用的 CSV 为 {uci_pos + uci_neg:,} 行 × 25 列）。")
    lines.append("")
    lines.append("### 2.4 规模、标签与正类比例")
    lines.append("")
    lines.append(f"- 行数：{len(uci):,}（= 契约 `n_total`），列数 25（ID + 23 特征 + 标签）。")
    lines.append(f"- 标签列：`{UCI_LABEL_RAW}`（规范化为 `{UCI_LABEL}`），1 = 违约（正类）。")
    lines.append(f"- 正类：{uci_pos:,} 条 / {len(uci):,} 条 = **{uci_rate:.4%}**；负类 {uci_neg:,} 条。")
    lines.append(f"- 校验：`src/data.py` 断言正类条数 == {UCI_EXPECTED_POSITIVES}（比例 {UCI_EXPECTED_POSITIVE_RATE:.4f}）。")
    lines.append("")
    lines.append("### 2.5 划分（`results/splits/splits.json` 的 `uci` 字段）")
    lines.append("")
    lines.append("按标签分层：每类内部 `np.random.RandomState(2025)` 置换，")
    lines.append("`n_train = round(0.7*n_c)`、`n_val = round(0.1*n_c)`、其余为 test；下标记为缓存行号。")
    lines.append("")
    uci_split_rows = [
        ["train", len(uci_split["train_idx"]), uci_train_counts[0], uci_train_counts[1],
         f"{uci_train_counts[1] / len(uci_split['train_idx']):.4%}"],
        ["val", len(uci_split["val_idx"]), uci_val_counts[0], uci_val_counts[1],
         f"{uci_val_counts[1] / len(uci_split['val_idx']):.4%}"],
        ["test", len(uci_split["test_idx"]), uci_test_counts[0], uci_test_counts[1],
         f"{uci_test_counts[1] / len(uci_split['test_idx']):.4%}"],
    ]
    lines.extend(_md_table(["划分", "条数", "负类(0)", "正类(1)", "正类比例"], uci_split_rows))
    lines.append("")
    lines.append(f"- 划分 SHA-256：`{uci_split['sha256']}`（算法见契约 1.2）。")
    lines.append("")
    lines.append("### 2.6 缓存与预处理")
    lines.append("")
    lines.append("- 缓存：`data/processed/uci_cache.csv`，30000 行 = 23 特征 + `default` 标签，列顺序固定：")
    lines.append(f"  数值列 {UCI_NUMERIC_COLUMNS}，")
    lines.append(f"  类别列 {UCI_CATEGORICAL_COLUMNS}，最后 `{UCI_LABEL}`；丢弃 `ID`，行序 = 原始数据行序。")
    lines.append("- 预处理（参数只在训练集拟合，写入 `results/splits/preprocess.json`）：")
    lines.append("  - one-hot：SEX / EDUCATION / MARRIAGE，类别集合**仅取自训练集**（升序），未知类别 → 全 0 行；")
    uc = pre["uci"]
    lines.append("    训练集类别：" + "；".join(f"{col} = {vals}" for col, vals in uc["categories"].items()) + "。")
    lines.append(f"  - 数值标准化：{len(UCI_NUMERIC_COLUMNS)} 列，(x-mean_train)/std_train，std=0 时置 1；")
    lines.append(f"  - 最终特征维数：{uc['n_numeric']}（数值）+ {uc['n_one_hot']}（one-hot）= **{uc['n_features']}**；特征顺序为数值列在前、one-hot 列在后。")
    lines.append("")
    lines.append("数值列训练集 mean / std：")
    lines.append("")
    stat_rows = [[f"`{col}`", f"{uc['mean'][col]:.6f}", f"{uc['std'][col]:.6f}"] for col in UCI_NUMERIC_COLUMNS]
    lines.extend(_md_table(["数值列", "mean_train", "std_train"], stat_rows))
    lines.append("")
    lines.append("## 3 自检与确定性")
    lines.append("")
    lines.append("- `python src/data.py --selfcheck` 打印并断言：三划分两两无交集、并集=全集、")
    lines.append("  UCI 每类每划分分层比例误差 ≤ 1、类别计数、缓存与 splits 一致、划分/原始文件哈希、")
    lines.append("  one-hot 维数与最终特征维数一致。")
    lines.append("- `--prepare` 幂等：原始文件 SHA-256 校验 → 已存在且一致的缓存不重写 → 划分/预处理参数/本文件")
    lines.append("  重新计算后与已有产物比对，重复运行的 `splits.json`、`splits_sha256.txt`、`preprocess.json`、")
    lines.append("  本文件逐字节一致。")
    lines.append("")
    path = root / "data" / "README_DATA.md"
    _write_text(path, "\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------------------
# --prepare
# --------------------------------------------------------------------------------------

def prepare_all(root: Path | str = ROOT) -> None:
    """一次跑通：原始文件校验 → 缓存 → 划分 → 预处理参数 → ``data/README_DATA.md``（幂等）。"""
    root = _root_path(root)
    started = time.perf_counter()
    _printf("=" * 78)
    _printf(f"data.py --prepare | project root: {root}")
    _printf("=" * 78)

    _printf("[1/5] 校验原始文件（大小 / SHA-256）...")
    raw_report = _raw_file_report(root, strict=True)
    for dataset in DATASETS:
        for name, info in raw_report[dataset].items():
            _printf(f"      {dataset:13s} {name:36s} {info['size']:>10,} B  {info['sha256'][:12]}...")
    _printf(f"      inputs digest: fashion_mnist={raw_report['_inputs_digest']['fashion_mnist'][:12]}... "
            f"uci={raw_report['_inputs_digest']['uci'][:12]}...")

    _printf("[2/5] 加载 / 生成缓存 ...")
    fm = load_fashion_mnist(root)
    _printf(f"      FashionMNIST: x_train {fm['x_train'].shape} {fm['x_train'].dtype}, "
            f"x_test {fm['x_test'].shape} {fm['x_test'].dtype}")
    del fm
    uci = load_uci(root)
    uci_labels = uci[UCI_LABEL].to_numpy(dtype=np.int64)
    positives = int(np.count_nonzero(uci_labels == 1))
    _printf(f"      UCI: {len(uci):,} 行 x {len(uci.columns)} 列, 正类 {positives:,} "
            f"({positives / len(uci):.4%})")
    del uci, uci_labels

    _printf("[3/5] 生成 / 校验数据划分 ...")
    splits_path = _splits_dir(root) / "splits.json"
    splits_existed = splits_path.is_file()
    # 复用 [1/5] 已算好的原始文件哈希；已有 splits.json 与复算结果不一致会抛错。
    splits = _build_and_save_splits(root, raw_report)
    _printf(f"      splits.json: {'已存在，复算一致，覆写同内容' if splits_existed else '已生成'}")
    for dataset in DATASETS:
        entry = splits[dataset]
        counts = entry["class_counts_train"]
        _printf(f"      {dataset:13s} train {len(entry['train_idx']):>6,} / val {len(entry['val_idx']):>5,} "
                f"/ test {len(entry['test_idx']):>5,}  sha256 {entry['sha256'][:12]}...")
        _printf(f"      {'':13s} class_counts_train {counts}")

    _printf("[4/5] 拟合预处理参数（仅训练集）并写出 preprocess.json ...")
    preprocess_path = _preprocess_path(root)
    preprocess_existed = preprocess_path.is_file()
    pre: dict = {}
    for dataset in DATASETS:
        parts = load_split_arrays(root, dataset)
        x_tr, x_val, x_te, params = preprocess_dataset(
            dataset, parts["x_train_raw"], parts["x_val_raw"], parts["x_test_raw"], splits, root
        )
        _sanity_preprocessed(dataset, x_tr, x_val, x_te)
        pre[dataset] = params
        _printf(f"      {dataset:13s} x_train {x_tr.shape} {x_tr.dtype} | x_val {x_val.shape} "
                f"| x_test {x_te.shape}")
        if dataset == "fashion_mnist":
            _printf(f"      {'':13s} mean={params['mean']:.8f} std={params['std']:.8f}")
        else:
            _printf(f"      {'':13s} categories={params['categories']} n_features={params['n_features']} "
                    f"(numeric {params['n_numeric']} + one-hot {params['n_one_hot']})")
        del parts, x_tr, x_val, x_te
    if preprocess_existed:
        old_pre = _read_json(preprocess_path)
        _require(
            old_pre == pre,
            "已有 results/splits/preprocess.json 与重新拟合结果不一致（原始数据或预处理逻辑被改动；"
            "如需重算请先删除 results/splits/preprocess.json）",
        )
        _printf("      preprocess.json: 已存在，复算一致，覆写同内容")
    _write_json(preprocess_path, pre)

    _printf("[5/5] 生成 data/README_DATA.md ...")
    readme_path = write_readme_data(root, raw_report=raw_report)
    _printf(f"      {readme_path}")

    elapsed = time.perf_counter() - started
    _printf("-" * 78)
    _printf(f"完成：缓存 / 划分 / 预处理参数 / README 全部就绪；耗时 {elapsed:.2f}s。")
    _printf("下一步：python src/data.py --selfcheck  （或直接开始训练）")


# --------------------------------------------------------------------------------------
# --selfcheck
# --------------------------------------------------------------------------------------

def _flat_mean_std_f32(arr: np.ndarray) -> tuple[float, float]:
    total = 0.0
    total_sq = 0.0
    count = 0
    for start in range(0, arr.shape[0], _FM_CHUNK_ROWS):
        chunk = arr[start:start + _FM_CHUNK_ROWS].astype(np.float64)
        total += float(chunk.sum())
        total_sq += float(np.square(chunk).sum())
        count += int(chunk.size)
    mean = total / count
    return mean, math.sqrt(max(total_sq / count - mean * mean, 0.0))


def _deep_close(a: object, b: object, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_deep_close(a[key], b[key], rel_tol, abs_tol) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_deep_close(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def selfcheck(root: Path | str = ROOT) -> bool:
    """打印并断言全部数据层自检项；全部通过返回 True，否则返回 False。"""
    root = _root_path(root)
    _printf("=" * 78)
    _printf(f"data.py --selfcheck | project root: {root}")
    _printf("=" * 78)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> bool:
        checks.append((name, bool(condition), detail))
        _printf(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
        return bool(condition)

    # ---------------- 1. 原始文件 ----------------
    _printf("\n-- 1. 原始文件 --")
    raw_report = _raw_file_report(root, strict=False)
    for dataset in DATASETS:
        files = raw_report[dataset]
        present = all(info.get("path") is not None for info in files.values())
        check(f"{dataset} 原始文件齐全", present,
              ", ".join(files.keys()))
        for name, info in files.items():
            if not present or info.get("sha256") is None:
                continue
            expected = _EXPECTED_RAW_SHA256.get(name)
            if expected is not None:
                check(f"原始文件 SHA-256 {name}", info["sha256"] == expected, info["sha256"][:12] + "...")
            expected_size = _EXPECTED_RAW_SIZE.get(name)
            if expected_size is not None:
                check(f"原始文件大小 {name}", info["size"] == expected_size, f"{info['size']:,} B")

    # ---------------- 2. splits 文件与哈希 ----------------
    _printf("\n-- 2. 数据划分（splits.json）--")
    try:
        splits = get_splits(root)
        splits_ok = True
    except Exception as exc:  # noqa: BLE001 - 自检需要把异常变成 FAIL
        check("splits.json 存在且哈希自洽", False, str(exc))
        splits_ok = False
        splits = {}
    if splits_ok:
        check("splits.json 存在且 sha256 自洽（读文件时已重算校验）", True,
              f"fashion_mnist={splits['fashion_mnist']['sha256'][:12]}... uci={splits['uci']['sha256'][:12]}...")
        sha_txt = _splits_dir(root) / "splits_sha256.txt"
        if sha_txt.is_file():
            lines = [ln for ln in sha_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            pairs = dict(ln.split("\t", 1) for ln in lines)
            check("splits_sha256.txt 与 splits.json 一致",
                  pairs.get("fashion_mnist") == splits["fashion_mnist"]["sha256"]
                  and pairs.get("uci") == splits["uci"]["sha256"],
                  "; ".join(f"{k}={v[:12]}..." for k, v in pairs.items()))
        else:
            check("splits_sha256.txt 存在", False)
        for dataset in DATASETS:
            check(f"{dataset} sha256_inputs 与当前原始文件一致",
                  splits[dataset]["sha256_inputs"] == raw_report["_inputs_digest"][dataset],
                  str(splits[dataset]["sha256_inputs"])[:12] + "...")

    # ---------------- 3. FashionMNIST 划分与缓存 ----------------
    _printf("\n-- 3. FashionMNIST 划分 / 缓存 --")
    if splits_ok:
        entry = splits["fashion_mnist"]
        train = np.asarray(entry["train_idx"], dtype=np.int64)
        val = np.asarray(entry["val_idx"], dtype=np.int64)
        test = np.asarray(entry["test_idx"], dtype=np.int64)
        check("FashionMNIST 大小 train/val/test = 50000/10000/10000",
              (len(train), len(val), len(test)) == (FM_N_TRAIN, FM_N_VAL, FM_N_TEST),
              f"{len(train)}/{len(val)}/{len(test)}")
        check("FashionMNIST train 与 val 无交集", np.intersect1d(train, val).size == 0)
        union = np.union1d(train, val)
        check("FashionMNIST train∪val = 官方训练集 0..59999",
              union.size == FM_N_TRAIN_OFFICIAL and bool(np.array_equal(union, np.arange(FM_N_TRAIN_OFFICIAL))))
        check("FashionMNIST test = 官方测试集 0..9999（原顺序）",
              bool(np.array_equal(test, np.arange(FM_N_TEST_OFFICIAL))))
        fm = load_fashion_mnist(root)
        check("FashionMNIST 缓存形状/dtype",
              fm["x_train"].shape == (FM_N_TRAIN_OFFICIAL, FM_IN_DIM) and fm["x_train"].dtype == np.uint8
              and fm["y_train"].shape == (FM_N_TRAIN_OFFICIAL,) and fm["y_train"].dtype == np.uint8
              and fm["x_test"].shape == (FM_N_TEST_OFFICIAL, FM_IN_DIM) and fm["x_test"].dtype == np.uint8
              and fm["y_test"].shape == (FM_N_TEST_OFFICIAL,) and fm["y_test"].dtype == np.uint8,
              f"x_train {fm['x_train'].shape} {fm['x_train'].dtype}")
        train_counts = np.bincount(fm["y_train"][train], minlength=len(FM_CLASSES)).tolist()
        test_counts = np.bincount(fm["y_test"][test], minlength=len(FM_CLASSES)).tolist()
        check("FashionMNIST 缓存与 splits 一致（train 类别计数）",
              train_counts == [int(v) for v in entry["class_counts_train"].values()],
              _fmt_counts(FM_CLASSES, train_counts))
        check("FashionMNIST 缓存与 splits 一致（test 类别计数）",
              test_counts == [int(v) for v in entry["class_counts_test"].values()],
              _fmt_counts(FM_CLASSES, test_counts))
        del fm

    # ---------------- 4. UCI 划分与缓存 ----------------
    _printf("\n-- 4. UCI 划分 / 分层 / 缓存 --")
    uci = load_uci(root)
    check("UCI 缓存 30000 行 x 24 列（23 特征 + default）",
          uci.shape == (UCI_N_TOTAL, UCI_N_FEATURES_IN + 1), f"{uci.shape}")
    check("UCI 缓存列顺序固定（20 数值 + 3 类别 + default）",
          list(uci.columns) == UCI_FEATURE_COLUMNS + [UCI_LABEL])
    uci_labels = uci[UCI_LABEL].to_numpy(dtype=np.int64)
    positives = int(np.count_nonzero(uci_labels == 1))
    check("UCI 正类条数/比例校验",
          positives == UCI_EXPECTED_POSITIVES,
          f"{positives:,}/{len(uci_labels):,} = {positives / len(uci_labels):.4%}")
    if splits_ok:
        entry = splits["uci"]
        train = np.asarray(entry["train_idx"], dtype=np.int64)
        val = np.asarray(entry["val_idx"], dtype=np.int64)
        test = np.asarray(entry["test_idx"], dtype=np.int64)
        check("UCI 大小 train/val/test = 21000/3000/6000",
              (len(train), len(val), len(test)) == (21000, 3000, 6000),
              f"{len(train)}/{len(val)}/{len(test)}")
        check("UCI 三划分两两无交集",
              np.intersect1d(train, val).size == 0 and np.intersect1d(train, test).size == 0
              and np.intersect1d(val, test).size == 0)
        union = np.union1d(np.union1d(train, val), test)
        check("UCI 三划分并集 = 全集 0..29999",
              union.size == UCI_N_TOTAL and bool(np.array_equal(union, np.arange(UCI_N_TOTAL))))
        total_counts = np.bincount(uci_labels, minlength=2)
        worst = 0.0
        detail_parts = []
        for split_name, idx in (("train", train), ("val", val), ("test", test)):
            actual = np.bincount(uci_labels[idx], minlength=2).astype(np.float64)
            expected = len(idx) * total_counts / UCI_N_TOTAL
            error = float(np.abs(actual - expected).max())
            worst = max(worst, error)
            detail_parts.append(f"{split_name}: err={error:.2f}, pos={int(actual[1])}/{len(idx)}")
        check("UCI 分层比例误差 <= 1（每类每划分）", worst <= 1.0 + 1e-9, "; ".join(detail_parts))
        train_counts = np.bincount(uci_labels[train], minlength=2).tolist()
        test_counts = np.bincount(uci_labels[test], minlength=2).tolist()
        check("UCI 缓存与 splits 一致（train/test 类别计数）",
              train_counts == [int(v) for v in entry["class_counts_train"].values()]
              and test_counts == [int(v) for v in entry["class_counts_test"].values()],
              f"train {train_counts}, test {test_counts}")

    # ---------------- 5. 预处理 ----------------
    _printf("\n-- 5. 预处理（preprocess.json / one-hot 维数）--")
    preprocess_path = _preprocess_path(root)
    preprocess_ok = preprocess_path.is_file()
    check("preprocess.json 存在", preprocess_ok, str(preprocess_path))
    if preprocess_ok and splits_ok:
        pre = _read_json(preprocess_path)
        fm_parts = load_split_arrays(root, "fashion_mnist")
        fm_transform, fm_params = _fit_fashion_mnist(fm_parts["x_train_raw"])
        check("FashionMNIST 预处理参数可复现（训练集重新拟合一致）",
              _deep_close(pre["fashion_mnist"], fm_params),
              f"mean={fm_params['mean']:.8f}, std={fm_params['std']:.8f}")
        fm_probe = fm_transform(fm_parts["x_train_raw"][:256])
        check("FashionMNIST 预处理输出 float32 (n,784)",
              fm_probe.dtype == np.float32 and fm_probe.shape == (256, FM_IN_DIM),
              f"{fm_probe.shape} {fm_probe.dtype}")
        del fm_parts, fm_probe

        uci_parts = load_split_arrays(root, "uci")
        uci_transform, uci_params = _fit_uci(
            (uci_parts["x_train_raw"], uci_parts["x_val_raw"], uci_parts["x_test_raw"])
        )
        uc = pre["uci"]
        one_hot_dim = int(sum(len(v) for v in uc["categories"].values()))
        n_features = len(UCI_NUMERIC_COLUMNS) + one_hot_dim
        _printf(f"      UCI one-hot 类别：{uc['categories']}")
        _printf(f"      UCI one-hot 维数 = {one_hot_dim}；数值特征 = {len(UCI_NUMERIC_COLUMNS)}；"
                f"最终特征维数 = {n_features}")
        check("UCI 预处理参数可复现（训练集重新拟合一致）", _deep_close(uc, uci_params))
        check("UCI one-hot 维数与最终特征维数一致",
              uc["n_one_hot"] == one_hot_dim and uc["n_features"] == n_features
              and len(uc["feature_names"]) == n_features,
              f"n_features={uc['n_features']}, feature_names={len(uc['feature_names'])}")
        uci_probe = uci_transform(uci_parts["x_test_raw"].iloc[:256])
        check("UCI 预处理输出 float32 且列数为最终特征维数",
              uci_probe.dtype == np.float32 and uci_probe.shape == (256, n_features),
              f"{uci_probe.shape} {uci_probe.dtype}")
        check("UCI one-hot 列取值为 0/1",
              bool(np.all((uci_probe[:, len(UCI_NUMERIC_COLUMNS):] == 0.0)
                          | (uci_probe[:, len(UCI_NUMERIC_COLUMNS):] == 1.0))))
        del uci_parts, uci_probe

    # ---------------- 6. README ----------------
    _printf("\n-- 6. data/README_DATA.md --")
    readme_path = root / "data" / "README_DATA.md"
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    check("README_DATA.md 存在", bool(readme_text), str(readme_path))
    if readme_text and splits_ok:
        check("README_DATA.md 含两数据集划分 SHA-256",
              splits["fashion_mnist"]["sha256"] in readme_text and splits["uci"]["sha256"] in readme_text)
        missing_hash = [
            name for dataset in DATASETS for name, info in raw_report[dataset].items()
            if info.get("sha256") and info["sha256"] not in readme_text
        ]
        check("README_DATA.md 含全部原始文件 SHA-256", not missing_hash, ", ".join(missing_hash))

    # ---------------- 汇总 ----------------
    failures = [name for name, ok, _ in checks if not ok]
    _printf("\n" + "-" * 78)
    if failures:
        _printf(f"自检失败：{len(failures)} / {len(checks)} 项未通过：")
        for name in failures:
            _printf(f"  - {name}")
        return False
    _printf(f"全部自检通过：{len(checks)} 项 PASS")
    return True


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="data.py",
        description="题目一 数据层：原始数据校验、缓存、划分、预处理参数与自检（契约见 docs/PROJECT_SPEC.md 第 1 节）",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true",
                       help="一次跑通：校验原始文件 -> 缓存 -> 划分 -> 预处理参数 -> README_DATA.md（幂等）")
    group.add_argument("--selfcheck", action="store_true",
                       help="打印并断言全部自检项（缓存后秒级）")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - 非交互输出流可能不支持
        pass
    if args.prepare:
        prepare_all(ROOT)
        return 0
    return 0 if selfcheck(ROOT) else 1


if __name__ == "__main__":
    raise SystemExit(main())
