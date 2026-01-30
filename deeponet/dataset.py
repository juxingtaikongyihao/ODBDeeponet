#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deeponet/dataset.py
高效 Dataset：基于 numpy memmap，按帧读取，不把整个 outputs 加载到内存。
返回：
  - branch: np.float32 (branch_dim,)
  - target: np.float32 (n_nodes, n_channels)
Dataset 不做 torch.Tensor 转换（训练脚本使用 torch.from_numpy(..., device=...) 做零拷贝转换）
"""
from __future__ import annotations
import os
from typing import Sequence, Optional, List
import numpy as np
from torch.utils.data import Dataset

class FramesDataset(Dataset):
    def __init__(self,
                 outputs_memmap: np.ndarray,
                 frame_indices: Sequence[int],
                 obs_idx: Sequence[int],
                 E_indices: Sequence[int],
                 branch_mean: Optional[np.ndarray] = None,
                 branch_std: Optional[np.ndarray] = None,
                 target_mean: Optional[np.ndarray] = None,
                 target_std: Optional[np.ndarray] = None,
                 normalize: bool = True):
        """
        outputs_memmap: np.memmap (n_frames, n_nodes, n_channels)
        frame_indices: list of frame indices to include
        obs_idx: indices of observation nodes
        E_indices: indices of E channels within channels
        Means/stds are numpy arrays (or None)
        """
        self.outputs = outputs_memmap
        self.indices = list(frame_indices)
        self.obs_idx = np.asarray(obs_idx, dtype=np.int64)
        self.E_indices = np.asarray(E_indices, dtype=np.int64)
        self.branch_mean = None if branch_mean is None else branch_mean.astype(np.float32)
        self.branch_std = None if branch_std is None else branch_std.astype(np.float32)
        self.target_mean = None if target_mean is None else target_mean.astype(np.float32)
        self.target_std = None if target_std is None else target_std.astype(np.float32)
        self.normalize = normalize

        # compute dims
        sample = self.outputs[self.indices[0]]
        self.n_nodes = sample.shape[0]
        self.n_channels = sample.shape[1]
        self.n_obs = self.obs_idx.shape[0]
        self.n_E = self.E_indices.shape[0]
        self.branch_dim = self.n_obs * max(1, self.n_E)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        fi = self.indices[idx]
        frame = self.outputs[fi]  # (n_nodes, n_channels), memmap read
        # branch: obs nodes x E channels
        if self.n_E > 0:
            obs_vals = frame[self.obs_idx][:, self.E_indices].astype(np.float32)  # (n_obs, n_E)
        else:
            # fallback: zeros
            obs_vals = np.zeros((self.n_obs, 1), dtype=np.float32)
        branch = obs_vals.reshape(-1)  # (branch_dim,)
        if self.normalize and (self.branch_mean is not None):
            branch = (branch - self.branch_mean) / self.branch_std
        target = frame.astype(np.float32)  # (n_nodes, n_channels)
        if self.normalize and (self.target_mean is not None):
            target = (target - self.target_mean[None, :]) / self.target_std[None, :]
        return branch, target