#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deeponet/infer.py
推理脚本（支持 chunked_inference）
示例：
  python deeponet/infer.py --data_dir data/train_data --model models_saved/deeponet/deeponet_best.pth --frame_idx 0 --out_dir preds
"""
from __future__ import annotations
import os
import argparse
import numpy as np
import torch

from deeponet.model import DeepONetMulti
from deeponet.utils import load_scaler, chunked_inference
from train_data.dataloader import load_data_dir  # project-level data loader if available

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default='data/train_data')
parser.add_argument('--model', dest='model_path', type=str, required=True)
parser.add_argument('--frame_idx', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='preds/deeponet')
parser.add_argument('--device', type=str, default=('cuda' if torch.cuda.is_available() else 'cpu'))
parser.add_argument('--chunk_size', type=int, default=8192)
parser.add_argument('--p', type=int, default=64)
parser.add_argument('--hidden_branch', type=int, default=256)
parser.add_argument('--hidden_trunk', type=int, default=256)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
device = torch.device(args.device)

# load data via train_data loader if present, otherwise direct np.load (compat)
trunk_coords = np.load(os.path.join(args.data_dir, 'trunk_coords.npy')).astype(np.float32)
outputs = np.load(os.path.join(args.data_dir, 'outputs.npy'), mmap_mode='r')
with open(os.path.join(args.data_dir, 'frames_outputs_channels.txt'), 'r', encoding='utf-8') as f:
    channels = [ln.strip() for ln in f if ln.strip()]
obs_idx = np.load(os.path.join(args.data_dir, 'obs_indices.npy'))
scaler = None
scaler_path = os.path.join(args.data_dir, 'scaler.npz')
if os.path.exists(scaler_path):
    scaler = load_scaler(scaler_path)

n_frames, n_nodes, n_channels = outputs.shape
E_indices = [i for i,c in enumerate(channels) if c.startswith('E')]
branch_dim = len(obs_idx) * max(1, len(E_indices))

# model
model = DeepONetMulti(branch_in=branch_dim, trunk_in=3, hidden_b=args.hidden_branch, hidden_t=args.hidden_trunk, p=args.p, Q=n_channels)
state = torch.load(args.model_path, map_location=device)
# if state is checkpoint, try to extract model_state_dict
if isinstance(state, dict) and 'model_state_dict' in state:
    state_dict = state['model_state_dict']
else:
    state_dict = state
model.load_state_dict(state_dict)
model.to(device).eval()
try:
    model = torch.compile(model)
except Exception:
    pass

# prepare branch
frame = outputs[args.frame_idx]
if len(E_indices) > 0:
    obs_vals = frame[obs_idx][:, E_indices].astype(np.float32).reshape(-1)
else:
    obs_vals = np.zeros((len(obs_idx),), dtype=np.float32).reshape(-1)
if scaler is not None:
    branch = (obs_vals - scaler['branch_mean']) / scaler['branch_std']
else:
    branch = obs_vals
branch_t = torch.from_numpy(branch[None, :]).to(device)

# inference (chunked)
pred_np = None
if n_nodes <= args.chunk_size:
    trunk_t = torch.from_numpy(trunk_coords).to(device)
    with torch.no_grad():
        out = model(branch_t, trunk_t)  # (1, n_nodes, Q)
        pred_np = out.cpu().numpy()[0]
else:
    pred_np = chunked_inference(model, branch_t, trunk_coords, device, chunk_size=args.chunk_size)[0]

# unnormalize if needed
if scaler is not None:
    pred_np = pred_np * scaler['target_std'][None, :] + scaler['target_mean'][None, :]

out_path = os.path.join(args.out_dir, f'pred_deeponet_frame{args.frame_idx}.npy')
np.save(out_path, pred_np)
print("Saved prediction to", out_path)