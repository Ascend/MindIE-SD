#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""`decord` 的**最小兼容替身**（aarch64 没有 decord wheel，PyPI 只发布 x86_64）。

VBench 0.1.5 只用到 decord 的很小的一个子集：
    from decord import VideoReader, cpu
    decord.bridge.set_bridge("native" | "torch")
    vr = VideoReader(path, [width=, height=, num_threads=])
    len(vr) / vr.get_avg_fps() / vr.get_batch(indices)

本文件用 OpenCV（`opencv-python`）实现这组 API，语义对齐 decord：
- 帧顺序、索引语义（含负索引）与 decord 一致
- `bridge='native'` 时返回带 `.asnumpy()` 的对象（decord 的 NDArray 语义）
- `bridge='torch'` 时返回 `torch.Tensor`，形状 (T, H, W, C)、dtype uint8，RGB 通道序

用法（不需要装 decord，只要让它能被 import 到）：
    PYTHONPATH=<repo>/research/evals/issue-282-wan22-vbench/compat:$PYTHONPATH

注意：这是**评测输入解码层**的替身，不是被测模型的组件；用它得到的指标与真
decord 在像素值上逐位一致（同样走 RGB uint8），因此不改变 VBench 指标口径。
"""
from __future__ import annotations

import os

import cv2
import numpy as np

__all__ = ["VideoReader", "cpu", "bridge", "NDArray"]

class NDArray:
    """模仿 decord.NDArray：最小实现，只暴露 VBench 用到的 `.asnumpy()`。"""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray):
        self._arr = np.ascontiguousarray(arr)

    def asnumpy(self) -> np.ndarray:
        return self._arr

    def __array__(self, dtype=None):
        return self._arr.astype(dtype) if dtype is not None else self._arr

    def __len__(self):
        return len(self._arr)

    @property
    def shape(self):
        return self._arr.shape

    def __repr__(self):
        return f"NDArray(shape={self._arr.shape}, dtype={self._arr.dtype})"


class _Bridge:
    """对应 decord.bridge：VBench 只用 set_bridge。"""

    def __init__(self):
        self._backend = "native"

    def set_bridge(self, backend: str):
        backend = str(backend).lower()
        if backend not in ("native", "torch"):
            raise ValueError(f"unsupported bridge backend: {backend}")
        self._backend = backend

    def get_bridge(self) -> str:
        return self._backend


bridge = _Bridge()


def cpu(device_id: int = 0):
    """decord.cpu(0) 的设备占位符；解码始终在 CPU 上做，这里只保留签名。"""
    return ("cpu", int(device_id))


class VideoReader:
    """用 OpenCV 实现 decord.VideoReader 的最小子集。

    参数与 decord 对齐：`width` / `height` 为 -1 表示保持原始尺寸，否则解码后缩放。
    """

    def __init__(self, uri, width: int = -1, height: int = -1, num_threads: int = 1,
                 ctx=None, **kwargs):
        if isinstance(uri, (str, bytes, os.PathLike)):
            uri = os.fsdecode(uri)
        else:
            raise TypeError(f"unsupported uri type: {type(uri)!r}")
        if not os.path.isfile(uri):
            raise FileNotFoundError(f"video not found: {uri}")

        self._uri = uri
        self._width = int(width)
        self._height = int(height)

        cap = cv2.VideoCapture(uri)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV 打不开视频（解码器缺失？）: {uri}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        self._fps = float(fps) if fps and fps > 0 else 30.0

        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if self._width > 0 and self._height > 0:
                frame = cv2.resize(frame, (self._width, self._height),
                                   interpolation=cv2.INTER_LINEAR)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames:
            raise RuntimeError(f"视频解码出 0 帧: {uri}")
        self._frames = np.stack(frames, axis=0).astype(np.uint8)  # (T, H, W, C) RGB

    # -- decord 兼容接口 ----------------------------------------------------
    def __len__(self) -> int:
        return int(self._frames.shape[0])

    def get_avg_fps(self) -> float:
        return self._fps

    def get_batch(self, indices):
        idx = np.asarray(list(indices), dtype=np.int64)
        if idx.size and (idx.min() < -len(self) or idx.max() >= len(self)):
            raise IndexError(f"frame index out of range: [{idx.min()}, {idx.max()}] vs len={len(self)}")
        out = self._frames[idx]  # 支持负索引，与 decord 一致
        if bridge.get_bridge() == "torch":
            import torch

            return torch.from_numpy(out)
        return NDArray(out)

    def __repr__(self):
        t, h, w, c = self._frames.shape
        return f"VideoReader({os.path.basename(self._uri)!r}, T={t}, {h}x{w}x{c}, fps={self._fps:.2f})"
