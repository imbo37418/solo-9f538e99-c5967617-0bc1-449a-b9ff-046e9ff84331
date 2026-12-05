"""三款内置二分类器：固定 NumPy 权重，对提交的工件特征做真实推理。

特征为 6 项工件复判指标，全部定义为“越大越差”的偏差 / 缺陷程度：

    0 size_abs_mm  尺寸偏差绝对值 (mm)      量程 scale = 0.50
    1 roughness_ra 表面粗糙度 Ra (um)       量程 scale = 3.00
    2 weight_abs_g  重量偏差绝对值 (g)       量程 scale = 2.00
    3 hardness_hrc  硬度偏差绝对值 (HRC)     量程 scale = 3.00
    4 defect_score  图像缺陷得分 (0~1)      量程 scale = 1.00
    5 elec_abs_pct 电参数偏差绝对值 (%)     量程 scale = 10.00

每个路线模型是一个线性二分类器（权重为出厂内置常量，不随请求变化）：

    xn_i = x_i / scale_i
    z    = bias - sum_i(w_i * xn_i)      # w_i >= 0 为各项“劣化重要性”
    p    = sigmoid(z)
    label = 1  -> 合格(PASS)；0 -> 不合格(FAIL)；阈值 0.5

三条路线权重侧重不同，因此对临界样本可能给出不同票；这正是“三票复判、
两票一致即回报”规则存在的意义。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# ---------------------------------------------------------------- 特征定义

FEATURES: list[dict[str, Any]] = [
    {"key": "size_abs_mm", "name": "尺寸偏差绝对值", "unit": "mm",
     "min": 0.0, "max": 0.5, "step": 0.01, "default": 0.05},
    {"key": "roughness_ra", "name": "表面粗糙度 Ra", "unit": "μm",
     "min": 0.0, "max": 3.0, "step": 0.05, "default": 0.30},
    {"key": "weight_abs_g", "name": "重量偏差绝对值", "unit": "g",
     "min": 0.0, "max": 2.0, "step": 0.01, "default": 0.10},
    {"key": "hardness_hrc", "name": "硬度偏差绝对值", "unit": "HRC",
     "min": 0.0, "max": 3.0, "step": 0.05, "default": 0.20},
    {"key": "defect_score", "name": "图像缺陷得分", "unit": "分",
     "min": 0.0, "max": 1.0, "step": 0.01, "default": 0.05},
    {"key": "elec_abs_pct", "name": "电参数偏差绝对值", "unit": "%",
     "min": 0.0, "max": 10.0, "step": 0.1, "default": 0.50},
]

FEATURE_COUNT = len(FEATURES)

LABEL_NAMES = {1: "合格", 0: "不合格"}
LABEL_CODES = {1: "PASS", 0: "FAIL"}

# ---------------------------------------------------------------- 路线元数据

ROUTE_IDS: tuple[str, ...] = ("c1", "c2", "c3")

ROUTE_META: dict[str, dict[str, str]] = {
    "c1": {
        "id": "c1",
        "name": "C1 尺寸复判器",
        "tag": "尺寸 / 重量项权重最高，判定偏严",
    },
    "c2": {
        "id": "c2",
        "name": "C2 外观视觉复判器",
        "tag": "粗糙度 / 图像缺陷项权重最高",
    },
    "c3": {
        "id": "c3",
        "name": "C3 综合均衡复判器",
        "tag": "六项权重均衡，偏置略宽（更易放行）",
    },
}

# ---------------------------------------------------------------- 内置权重

# w：各项劣化重要性（非负）；scale：归一化量程；bias：分类偏置。
MODELS: dict[str, dict[str, np.ndarray | float]] = {
    "c1": {
        "w": np.array([2.2, 0.6, 0.8, 0.5, 1.2, 0.7], dtype=np.float64),
        "scale": np.array([0.5, 3.0, 2.0, 3.0, 1.0, 10.0], dtype=np.float64),
        "bias": 2.2,
    },
    "c2": {
        "w": np.array([0.6, 2.0, 0.5, 0.8, 2.4, 0.6], dtype=np.float64),
        "scale": np.array([0.5, 3.0, 2.0, 3.0, 1.0, 10.0], dtype=np.float64),
        "bias": 2.0,
    },
    "c3": {
        "w": np.array([1.2, 1.2, 1.0, 1.0, 1.2, 1.0], dtype=np.float64),
        "scale": np.array([0.5, 3.0, 2.0, 3.0, 1.0, 10.0], dtype=np.float64),
        "bias": 2.8,
    },
}

# ---------------------------------------------------------------- 演示 / 实测预置样本

PRESETS: dict[str, list[float]] = {
    # 三项模型一致判合格（余量充足）
    "clear_pass": [0.02, 0.30, 0.10, 0.20, 0.05, 0.50],
    # 三项模型一致判不合格（各项严重超差）
    "clear_fail": [0.45, 2.60, 1.80, 2.60, 0.90, 9.00],
    # C1 合格(临界) / C2 不合格 / C3 合格：前两票分歧，第三票又被超时拖住
    "split": [0.03, 2.40, 0.20, 0.30, 0.85, 1.00],
    # C1、C2 一致判不合格，C3 临界判合格：用于“迟到票不得改结果”
    "late_disagree": [0.25, 1.50, 0.40, 0.60, 0.55, 2.00],
}

PRESET_LABELS: dict[str, str] = {
    "clear_pass": "清晰合格样（三路一致 PASS）",
    "clear_fail": "清晰不合格样（三路一致 FAIL）",
    "split": "分歧样（C1=PASS, C2=FAIL, C3=PASS）",
    "late_disagree": "迟到争议样（C1=C2=FAIL, C3=PASS）",
}


# ---------------------------------------------------------------- 推理

def sigmoid(z: float) -> float:
    """数值稳定的 sigmoid。"""
    if z >= 0.0:
        e = math.exp(-min(z, 500.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -500.0))
    return e / (1.0 + e)


def infer(route_id: str, features: list[float] | np.ndarray) -> dict[str, Any]:
    """按指定路线的内置权重做一次真实 NumPy 二分类推理。

    返回 label / probability / score，供引擎记账与页面展示。
    """
    if route_id not in MODELS:
        raise KeyError(f"未知分类路线: {route_id}")
    model = MODELS[route_id]
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (FEATURE_COUNT,):
        raise ValueError(f"特征维度应为 {FEATURE_COUNT}，实际为 {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("特征中存在 NaN/Inf")

    xn = x / model["scale"]  # type: ignore[operator]
    w = model["w"]
    bias = float(model["bias"])  # type: ignore[arg-type]
    score = float(bias - np.dot(w, xn))  # type: ignore[arg-type]
    probability = sigmoid(score)
    label = int(probability >= 0.5)
    return {
        "route_id": route_id,
        "label": label,
        "label_name": LABEL_NAMES[label],
        "label_code": LABEL_CODES[label],
        "probability": round(probability, 6),
        "score": round(score, 6),
    }


def parse_features(raw: Any) -> list[float]:
    """校验并归一化提交的特征数组；非法输入抛 ValueError（由 Web 层转 400）。"""
    if not isinstance(raw, list) or len(raw) != FEATURE_COUNT:
        raise ValueError(f"features 必须是长度为 {FEATURE_COUNT} 的数字数组")
    out: list[float] = []
    for i, (value, meta) in enumerate(zip(raw, FEATURES)):
        # bool 是 int 的子类，显式排除
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"第 {i + 1} 项「{meta['name']}」必须是数字")
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"第 {i + 1} 项「{meta['name']}」不能是 NaN/Inf")
        if f < meta["min"] - 1e-9 or f > meta["max"] + 1e-9:
            raise ValueError(
                f"「{meta['name']}={f:g}」超出允许范围 "
                f"[{meta['min']:g}, {meta['max']:g}] {meta['unit']}"
            )
        out.append(f)
    return out


def parse_limit(raw: Any) -> float:
    """校验判定时限（秒，从收件时刻算起）。"""
    if raw is None:
        return 5.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("deadline_sec 必须是数字（秒）")
    limit = float(raw)
    if not math.isfinite(limit):
        raise ValueError("deadline_sec 不能是 NaN/Inf")
    if limit < 0.2 or limit > 3600.0:
        raise ValueError("deadline_sec 允许范围为 [0.2, 3600] 秒")
    return limit


def model_public(route_id: str) -> dict[str, Any]:
    """供页面展示的模型信息（权重、量程、偏置）。"""
    model = MODELS[route_id]
    w = [float(v) for v in model["w"]]  # type: ignore[union-attr]
    scale = [float(v) for v in model["scale"]]  # type: ignore[union-attr]
    return {
        "route_id": route_id,
        "name": ROUTE_META[route_id]["name"],
        "tag": ROUTE_META[route_id]["tag"],
        "bias": float(model["bias"]),  # type: ignore[arg-type]
        "formula": "z = bias - Σ w_i · (x_i / scale_i)；p = sigmoid(z)；label = p ≥ 0.5",
        "weights": [
            {
                "key": meta["key"],
                "name": meta["name"],
                "unit": meta["unit"],
                "w": w[i],
                "scale": scale[i],
            }
            for i, meta in enumerate(FEATURES)
        ],
    }
