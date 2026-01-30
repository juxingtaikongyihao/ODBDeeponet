#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deeponet/utils.py
常用工具：
 - chunked_inference: 当节点很多时按节点分块推理以节省显存
 - save_scaler / load_scaler
 - EarlyStopping 简单实现
"""
from __future__ import annotations
import os
import numpy as np
import torch
import time
from typing import Dict

def save_scaler(path: str, scaler: Dict[str, np.ndarray]):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path,
                        branch_mean=scaler['branch_mean'].astype(np.float32),
                        branch_std=scaler['branch_std'].astype(np.float32),
                        target_mean=scaler['target_mean'].astype(np.float32),
                        target_std=scaler['target_std'].astype(np.float32))

def load_scaler(path: str):
    d = np.load(path)
    return {
        'branch_mean': d['branch_mean'],
        'branch_std': d['branch_std'],
        'target_mean': d['target_mean'],
        'target_std': d['target_std']
    }

class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float('inf')
        self.counter = 0

    def step(self, value: float) -> bool:
        if value + self.min_delta < self.best:
            self.best = value
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

def chunked_inference(model: torch.nn.Module,
                      branch_batch: torch.Tensor,
                      trunk_coords: np.ndarray,
                      device: torch.device,
                      chunk_size: int = 8192) -> np.ndarray:
    """
    分块推理：把 trunk_coords (n_nodes, 3) 分块，用 model(branch, trunk_chunk) 逐块推理并拼接返回
    输入:
      - model: callable(branch_tensor, trunk_chunk_tensor) -> (B, chunk, Q)
      - branch_batch: torch.Tensor on device (B, branch_dim)
      - trunk_coords: numpy array on cpu (n_nodes, 3)
    返回: numpy array (B, n_nodes, Q)
    """
    model.eval()
    N = int(trunk_coords.shape[0])
    preds = []
    trunk_np = trunk_coords.astype(np.float32)
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            trunk_chunk = torch.from_numpy(trunk_np[start:end]).to(device, non_blocking=True)
            out = model(branch_batch, trunk_chunk)  # (B, chunk, Q)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds, axis=1)  # (B, N, Q)