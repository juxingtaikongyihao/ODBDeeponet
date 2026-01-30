#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deeponet/train.py

Only use files produced by prepare_data_from_odbs.py (deeponet_* names).
Behavior:
 - Required (must exist in --data_dir):
     deeponet_trunk_coords.npy
     deeponet_outputs.npy
     deeponet_outputs_channels.txt
 - Optional:
     deeponet_obs_indices.npy    (if absent, will random-select obs indices in memory)
     deeponet_scaler.npz        (if absent, scaler will be computed and saved as deeponet_scaler.npz unless --no_write_scaler)
 - This script WILL NOT touch or delete any legacy standard-named files (trunk_coords.npy, outputs.npy, frames_outputs_channels.txt, obs_indices.npy, scaler.npz).
"""
from __future__ import annotations
import os
import sys
import time
import argparse
import math
import traceback
import numpy as np

# Ensure project root is on sys.path so imports work when running script directly
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from deeponet.model import DeepONetMulti
from deeponet.dataset import FramesDataset
from deeponet.utils import load_scaler, save_scaler, EarlyStopping

# ---------------- CLI ----------------
parser = argparse.ArgumentParser(description="Train DeepONet (use only deeponet_* files)")
parser.add_argument('--data_dir', type=str, default='data/train_data', help='train_data dir (must contain deeponet_*.npy/txt files)')
parser.add_argument('--save_dir', type=str, default='models_saved/deeponet', help='model save dir')
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--p', type=int, default=64)
parser.add_argument('--hidden_branch', type=int, default=256)
parser.add_argument('--hidden_trunk', type=int, default=256)
parser.add_argument('--val_frac', type=float, default=0.1)
parser.add_argument('--patience', type=int, default=20)
parser.add_argument('--reduce_factor', type=float, default=0.5)
parser.add_argument('--reduce_patience', type=int, default=5)
parser.add_argument('--min_lr', type=float, default=1e-6)
parser.add_argument('--weight_decay', type=float, default=1e-6)
parser.add_argument('--device', type=str, default=('cuda' if torch.cuda.is_available() else 'cpu'))
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--no_write_scaler', action='store_true', help='If set, do not save computed scaler deeponet_scaler.npz')
parser.add_argument('--save_obs', action='store_true', help='If set and obs generated randomly, save as deeponet_obs_indices.npy')
args = parser.parse_args()

# ---------------- utilities ----------------
def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

def find_deeponet_files(data_dir: str):
    trunk = os.path.join(data_dir, 'deeponet_trunk_coords.npy')
    outputs = os.path.join(data_dir, 'deeponet_outputs.npy')
    channels = os.path.join(data_dir, 'deeponet_outputs_channels.txt')
    obs = os.path.join(data_dir, 'deeponet_obs_indices.npy')        # optional
    scaler = os.path.join(data_dir, 'deeponet_scaler.npz')         # optional
    missing = []
    if not os.path.exists(trunk):
        missing.append('deeponet_trunk_coords.npy')
    if not os.path.exists(outputs):
        missing.append('deeponet_outputs.npy')
    if not os.path.exists(channels):
        missing.append('deeponet_outputs_channels.txt')
    if missing:
        raise FileNotFoundError(f"Missing required deeponet_* files in {data_dir}: {', '.join(missing)}")
    return trunk, outputs, channels, obs if os.path.exists(obs) else None, scaler if os.path.exists(scaler) else None

# ---------------- setup ----------------
os.makedirs(args.save_dir, exist_ok=True)
writer = SummaryWriter(log_dir=os.path.join('logs', f"deeponet_{int(time.time())}"))
device = torch.device(args.device)
torch.backends.cudnn.benchmark = True
torch.manual_seed(args.seed)
np.random.seed(args.seed)

data_dir = args.data_dir
try:
    trunk_path, outputs_path, channels_path, obs_path, deeponet_scaler_path = find_deeponet_files(data_dir)
    log(f"Found deeponet_* files: trunk={trunk_path}, outputs={outputs_path}, channels={channels_path}, obs={obs_path or '<none>'}, scaler={deeponet_scaler_path or '<none>'}")
except FileNotFoundError as e:
    log(str(e))
    sys.exit(1)

# load data
trunk_coords = np.load(trunk_path).astype(np.float32)
outputs = np.load(outputs_path, mmap_mode='r')
with open(channels_path, 'r', encoding='utf-8') as f:
    channels = [ln.strip() for ln in f if ln.strip()]

n_frames, n_nodes, n_channels = outputs.shape
E_indices = [i for i, c in enumerate(channels) if c.startswith('E')]

# obs indices
if obs_path is not None:
    obs_idx = np.load(obs_path).astype(np.int64)
    log(f"Loaded deeponet_obs_indices.npy (n_obs={len(obs_idx)})")
else:
    n_obs = min(200, max(4, n_nodes // 10))
    rng = np.random.RandomState(args.seed)
    obs_idx = rng.choice(np.arange(n_nodes), size=n_obs, replace=False).astype(np.int64)
    log(f"deeponet_obs_indices.npy not found — using random obs indices in memory (n_obs={len(obs_idx)}). Use --save_obs to persist as deeponet_obs_indices.npy after training")

# scaler handling
if deeponet_scaler_path is not None:
    scaler = load_scaler(deeponet_scaler_path)
    log(f"Loaded scaler from {deeponet_scaler_path}")
else:
    log("deeponet_scaler.npz not found — computing scaler from deeponet_outputs.npy (this may take time)...")
    n_E = len(E_indices)
    branch_dim = len(obs_idx) * max(1, n_E)
    branch_sum = np.zeros((branch_dim,), dtype=np.float64)
    branch_sumsq = np.zeros_like(branch_sum)
    target_sum = np.zeros((n_channels,), dtype=np.float64)
    target_sumsq = np.zeros_like(target_sum)
    count_branch = 0
    count_target = 0
    for fi in range(n_frames):
        frame = outputs[fi]
        if n_E > 0:
            obs_vals = frame[obs_idx][:, E_indices].reshape(-1).astype(np.float64)
        else:
            obs_vals = np.zeros((branch_dim,), dtype=np.float64)
        branch_sum += obs_vals
        branch_sumsq += obs_vals**2
        count_branch += 1
        target_sum += frame.sum(axis=0)
        target_sumsq += (frame**2).sum(axis=0)
        count_target += frame.shape[0]
    branch_mean = (branch_sum / max(1, count_branch)).astype(np.float32)
    branch_var = (branch_sumsq / max(1, count_branch)) - (branch_mean.astype(np.float64)**2)
    branch_std = np.sqrt(np.maximum(branch_var, 1e-12)).astype(np.float32)
    target_mean = (target_sum / max(1, count_target)).astype(np.float32)
    target_var = (target_sumsq / max(1, count_target)) - (target_mean.astype(np.float64)**2)
    target_std = np.sqrt(np.maximum(target_var, 1e-12)).astype(np.float32)
    scaler = {'branch_mean': branch_mean, 'branch_std': branch_std, 'target_mean': target_mean, 'target_std': target_std}
    if not args.no_write_scaler:
        out_scaler_p = os.path.join(data_dir, 'deeponet_scaler.npz')
        save_scaler(out_scaler_p, scaler)
        log(f"Saved computed scaler to {out_scaler_p}")
    else:
        log("Computed scaler but --no_write_scaler specified (not saved)")

# split frames
indices = np.arange(n_frames)
np.random.shuffle(indices)
n_val = max(1, int(math.floor(args.val_frac * n_frames)))
val_indices = indices[:n_val].tolist()
train_indices = indices[n_val:].tolist()
log(f"Frames: total={n_frames}, train={len(train_indices)}, val={len(val_indices)}")

# datasets & loaders
train_ds = FramesDataset(outputs, train_indices, obs_idx, E_indices,
                         branch_mean=scaler['branch_mean'], branch_std=scaler['branch_std'],
                         target_mean=scaler['target_mean'], target_std=scaler['target_std'],
                         normalize=True)
val_ds = FramesDataset(outputs, val_indices, obs_idx, E_indices,
                       branch_mean=scaler['branch_mean'], branch_std=scaler['branch_std'],
                       target_mean=scaler['target_mean'], target_std=scaler['target_std'],
                       normalize=True)

train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))
val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))

# model / optimizer / scheduler
branch_dim = len(obs_idx) * max(1, len(E_indices))
model = DeepONetMulti(branch_in=branch_dim, trunk_in=3, hidden_b=args.hidden_branch, hidden_t=args.hidden_trunk, p=args.p, Q=n_channels).to(device)
try:
    model = torch.compile(model)
    log("torch.compile enabled")
except Exception:
    log("torch.compile not enabled or failed — continuing without compile")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.reduce_factor, patience=args.reduce_patience, min_lr=args.min_lr, verbose=True)
criterion = nn.MSELoss()
scaler_amp = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

trunk_coords_tensor = torch.tensor(trunk_coords.astype(np.float32), dtype=torch.float32, device=device)

earlystop = EarlyStopping(patience=args.patience, min_delta=1e-8)
best_val = float('inf')
best_path = os.path.join(args.save_dir, 'deeponet_best.pth')
ckpt_path = os.path.join(args.save_dir, 'deeponet_checkpoint.pth')

# training loop
for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    model.train()
    train_loss_acc = 0.0
    train_n = 0
    for branch_np, target_np in train_loader:
        branch = torch.from_numpy(branch_np).to(device, non_blocking=True)
        target = torch.from_numpy(target_np).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            pred = model(branch, trunk_coords_tensor)  # (B, n_nodes, Q)
            loss = criterion(pred, target)
        scaler_amp.scale(loss).backward()
        scaler_amp.step(optimizer)
        scaler_amp.update()
        bs = branch.shape[0]
        train_loss_acc += loss.item() * bs
        train_n += bs
    train_loss = train_loss_acc / max(1, train_n)

    # validation
    model.eval()
    val_loss_acc = 0.0
    val_n = 0
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
        for branch_np, target_np in val_loader:
            branch = torch.from_numpy(branch_np).to(device, non_blocking=True)
            target = torch.from_numpy(target_np).to(device, non_blocking=True)
            pred = model(branch, trunk_coords_tensor)
            loss = criterion(pred, target)
            vb = branch.shape[0]
            val_loss_acc += loss.item() * vb
            val_n += vb
    val_loss = val_loss_acc / max(1, val_n)

    scheduler.step(val_loss)
    writer.add_scalar('loss/train', train_loss, epoch)
    writer.add_scalar('loss/val', val_loss, epoch)
    elapsed = time.time() - t0
    log(f"Epoch {epoch}/{args.epochs} train={train_loss:.6e} val={val_loss:.6e} lr={optimizer.param_groups[0]['lr']:.3e} time={elapsed:.1f}s")

    # checkpoint & early stop
    if val_loss + 1e-9 < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), best_path)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_amp_state_dict': scaler_amp.state_dict(),
            'val_loss': val_loss
        }, ckpt_path)
        log("Saved best model to " + best_path)
    if earlystop.step(val_loss):
        log("Early stopping triggered.")
        break

# final save
final_path = os.path.join(args.save_dir, 'deeponet_final.pth')
torch.save(model.state_dict(), final_path)
log(f"Training finished. best_val: {best_val:.6e}. best: {best_path}, final: {final_path}")
writer.close()

# optionally persist randomly generated obs indices
if (obs_path is None) and args.save_obs:
    save_p = os.path.join(data_dir, 'deeponet_obs_indices.npy')
    try:
        np.save(save_p, obs_idx.astype(np.int32))
        log(f"Saved generated obs indices to {save_p}")
    except Exception:
        log("Failed to save generated obs indices: " + traceback.format_exc())