#!/usr/bin/env python3
# compare_models.py
# 对已训练好的各模型逐个进行推理评估并生成对比报告（MSE, RMSE, MAE）
# 兼容 PyTorch 2.9.0 + CUDA 13，支持分块（chunked）推理以节省显存。
#
# 用法示例：
#   python compare_models.py \
#     --data_dir data/train_data \
#     --models_dir models_saved \
#     --models deeponet,RNN,CNN,seq2seq,transformer \
#     --out_report report.json \
#     --device cuda \
#     --batch_frames 4 \
#     --chunk_size 8192
#
# 说明：
# - 脚本默认在 models_saved/<ModelName>/<modelname>_best.pth 中寻找模型权重（名称不区分大小写）。
#   例如： models_saved/deeponet/deeponet_best.pth, models_saved/RNN/rnn_best.pth 等。
# - 如果找不到 best 文件，会尝试加载 *_final.pth。
# - 如果你的训练时使用了不同的超参（hidden sizes, p等），请通过 CLI 覆盖相应参数。
# - 若数据量或节点数很大，请使用 --chunk_size 指定每次处理多少个节点（分块推理）。
# - 评估使用的数据帧：默认评估全部帧；可用 --frame_indices_file 指定要评估的帧索引（每行一个整数）。
#
# 输出：
# - human-readable table 打印在 stdout
# - JSON 报告文件 (--out_report)（含每个模型总体指标与分通道指标）
# - per-model per-channel CSV（若指定 --out_dir, 默认为 ./reports/）
#
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn

# 要求项目根目录在 PYTHONPATH，这样可以直接导入本项目模块
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 统一的数据加载接口（train_data）
from dataloader import load_data_dir

# 模型导入映射（模块路径 -> class name）
MODEL_INFO = {
    "deeponet": {"module": "deeponet.model", "class": "DeepONetMulti", "weight_pattern": "deeponet_best.pth"},
    "RNN": {"module": "RNN.model", "class": "NodeRNN", "weight_pattern": "rnn_best.pth"},
    "CNN": {"module": "CNN.model", "class": "NodeCNN", "weight_pattern": "cnn_best.pth"},
    "seq2seq": {"module": "seq2seq.model", "class": "Seq2SeqLSTM", "weight_pattern": "seq2seq_best.pth"},
    "transformer": {"module": "transformer.model", "class": "NodeTransformer", "weight_pattern": "transformer_best.pth"},
}

# Helper: dynamic import
def import_model_class(module_path: str, class_name: str):
    mod = __import__(module_path, fromlist=[class_name])
    return getattr(mod, class_name)

# Chunked inference helper: compute model outputs chunk by chunk in node dimension
def chunked_predict(model, branch_batch: torch.Tensor, trunk_coords: torch.Tensor,
                    device: torch.device, chunk_size: int) -> torch.Tensor:
    """
    Args:
      model: callable (branch_batch, trunk_chunk) -> (B, chunk, Q)
      branch_batch: (B, branch_dim) on device
      trunk_coords: (n_nodes, 3) on CPU or device
      chunk_size: nodes per chunk
    Returns:
      pred_all: np.ndarray shape (B, n_nodes, Q) on CPU
    """
    model.eval()
    N = trunk_coords.shape[0]
    preds = []
    # ensure trunk coords in CPU/float32; we'll move chunk to device inside loop
    trunk_np = trunk_coords.astype(np.float32)
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            trunk_chunk = torch.tensor(trunk_np[start:end], dtype=torch.float32, device=device)  # (chunk,3)
            pred_chunk = model(branch_batch.to(device), trunk_chunk)  # (B, chunk, Q)
            preds.append(pred_chunk.cpu().numpy())
    return np.concatenate(preds, axis=1)  # (B, N, Q)

# Metric computations
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """
    y_true, y_pred: shape (N_samples, n_nodes, n_channels)
    Returns dict: MSE, RMSE, MAE (scalars) and per_channel arrays
    """
    diff = y_pred - y_true
    mse = np.mean(diff**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(diff))
    # per-channel
    # reshape to (-1, n_channels)
    resh_t = y_true.reshape(-1, y_true.shape[-1])
    resh_p = y_pred.reshape(-1, y_pred.shape[-1])
    per_channel_mse = np.mean((resh_p - resh_t)**2, axis=0).tolist()
    per_channel_rmse = np.sqrt(np.array(per_channel_mse)).tolist()
    per_channel_mae = np.mean(np.abs(resh_p - resh_t), axis=0).tolist()
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "per_channel_mse": per_channel_mse,
        "per_channel_rmse": per_channel_rmse,
        "per_channel_mae": per_channel_mae
    }

def find_weight_file(models_dir: str, model_name: str, pattern: str):
    """
    Look for best/final weight file inside models_dir/<model_name>/
    Preference order: pattern (e.g., deeponet_best.pth), *_best.pth, *_final.pth, *.pth
    """
    md = Path(models_dir) / model_name
    if not md.exists():
        return None
    # first try exact common names
    candidates = list(md.glob(pattern)) if "*" in pattern else [md / pattern]
    if candidates:
        for c in candidates:
            if c.exists():
                return str(c)
    # try *_best.pth
    bests = list(md.glob("*_best.pth"))
    if bests:
        return str(bests[0])
    finals = list(md.glob("*_final.pth"))
    if finals:
        return str(finals[0])
    pths = list(md.glob("*.pth"))
    if pths:
        return str(pths[0])
    return None

def prepare_branch_and_trunk_for_model(batch_frame_indices: List[int],
                                       outputs_memmap,
                                       obs_idx: np.ndarray,
                                       E_indices: List[int],
                                       scaler: Optional[dict]):
    """
    Given a list of frame indices, produce:
      - branch_batch_np: np.float32 (B, branch_dim)
      - target_batch_np: np.float32 (B, n_nodes, n_channels)
    (normalization applied if scaler provided)
    """
    B = len(batch_frame_indices)
    n_nodes, n_channels = outputs_memmap.shape[1], outputs_memmap.shape[2]
    n_obs = len(obs_idx); n_E = len(E_indices)
    branch_dim = n_obs * n_E
    branch_batch = np.zeros((B, branch_dim), dtype=np.float32)
    target_batch = np.zeros((B, n_nodes, n_channels), dtype=np.float32)
    for i, fi in enumerate(batch_frame_indices):
        frame = outputs_memmap[fi]  # (n_nodes, n_channels)
        target = frame.astype(np.float32)
        obs_vals = frame[obs_idx][:, E_indices].astype(np.float32).reshape(-1)  # (branch_dim,)
        branch_batch[i] = obs_vals
        target_batch[i] = target
    if scaler is not None:
        branch_batch = (branch_batch - scaler['branch_mean'][None,:]) / scaler['branch_std'][None,:]
        target_batch = (target_batch - scaler['target_mean'][None,:]) / scaler['target_std'][None,:]
    return branch_batch, target_batch

def build_model_instance(model_key: str, args_kwargs: dict, device: torch.device, n_channels: int):
    """
    Instantiate model for model_key with reasonable defaults or overrides in args_kwargs.
    """
    info = MODEL_INFO[model_key]
    cls = import_model_class(info["module"], info["class"])
    # Decide constructor signature by model key
    if model_key == "deeponet":
        branch_in = args_kwargs.get("branch_dim")
        p = args_kwargs.get("p", 64)
        hb = args_kwargs.get("hidden_branch", 256)
        ht = args_kwargs.get("hidden_trunk", 256)
        mdl = cls(branch_in=branch_in, trunk_in=3, hidden_b=hb, hidden_t=ht, p=p, Q=n_channels)
    elif model_key == "RNN":
        branch_in = args_kwargs.get("branch_dim")
        hb = args_kwargs.get("hidden_branch", 256)
        ht = args_kwargs.get("hidden_trunk", 512)
        mdl = cls(branch_in=branch_in, trunk_in=3, branch_embed=hb, lstm_hidden=ht, lstm_layers=2, Q=n_channels)
    elif model_key == "CNN":
        branch_in = args_kwargs.get("branch_dim")
        hb = args_kwargs.get("hidden_branch", 128)
        ht = args_kwargs.get("hidden_trunk", 256)
        channels = args_kwargs.get("conv_channels", [128,256,256])
        mdl = cls(branch_in=branch_in, trunk_in=3, branch_embed=hb, channels=channels, Q=n_channels)
    elif model_key == "seq2seq":
        obs_feat_dim = 3 + args_kwargs.get("n_E")
        hb = args_kwargs.get("hidden_branch", 256)
        ht = args_kwargs.get("hidden_trunk", 512)
        mdl = cls(obs_feat_dim=obs_feat_dim, enc_hidden=hb, enc_layers=2, dec_hidden=ht, dec_layers=2, Q=n_channels)
    elif model_key == "transformer":
        obs_feat_dim = 3 + args_kwargs.get("n_E")
        d_model = args_kwargs.get("d_model", 256)
        nhead = args_kwargs.get("nhead", 8)
        enc_layers = args_kwargs.get("enc_layers", 3)
        dec_layers = args_kwargs.get("dec_layers", 3)
        mdl = cls(obs_feat_dim=obs_feat_dim, trunk_feat_dim=3, d_model=d_model, nhead=nhead,
                  num_encoder_layers=enc_layers, num_decoder_layers=dec_layers, Q=n_channels)
    else:
        raise RuntimeError("Unsupported model: " + model_key)
    mdl.to(device)
    return mdl

def main():
    p = argparse.ArgumentParser(description="Compare trained models on specified frames; generate report (MSE/RMSE/MAE).")
    p.add_argument('--data_dir', type=str, default='data/train_data', help='train_data directory')
    p.add_argument('--models_dir', type=str, default='models_saved', help='directory containing per-model folders')
    p.add_argument('--models', type=str, default='deeponet,RNN,CNN,seq2seq,transformer', help='comma-separated model names to evaluate (case-sensitive keys: deeponet,RNN,CNN,seq2seq,transformer)')
    p.add_argument('--frame_indices_file', type=str, default=None, help='optional file listing frame indices to evaluate (one per line). If omitted, evaluate on all frames.')
    p.add_argument('--batch_frames', type=int, default=4, help='number of frames to process per batch (memory control)')
    p.add_argument('--chunk_size', type=int, default=8192, help='node chunk size for trunk (to limit memory use). Set large for speed if memory allows.')
    p.add_argument('--device', type=str, default=('cuda' if torch.cuda.is_available() else 'cpu'), help='device for inference')
    p.add_argument('--out_report', type=str, default='comparison_report.json', help='path to JSON report output')
    p.add_argument('--out_dir', type=str, default='reports', help='directory to save per-model per-channel CSVs')
    p.add_argument('--p', type=int, default=64, help='deeponet p (if needed)')
    p.add_argument('--hidden_branch', type=int, default=256, help='default hidden branch for model instantiation (override if saved model needs different)')
    p.add_argument('--hidden_trunk', type=int, default=256, help='default hidden trunk...')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    trunk_coords, outputs, channels, obs_idx, E_indices, scaler, frame_index_map = load_data_dir(args.data_dir)
    n_frames, n_nodes, n_channels = outputs.shape
    n_E = len(E_indices)
    branch_dim = len(obs_idx) * n_E

    # eval frames
    if args.frame_indices_file:
        with open(args.frame_indices_file, 'r') as f:
            eval_indices = [int(line.strip()) for line in f if line.strip()]
    else:
        eval_indices = list(range(n_frames))

    # Prepare common args for model construction
    common_kwargs = {
        "branch_dim": branch_dim,
        "p": args.p,
        "hidden_branch": args.hidden_branch,
        "hidden_trunk": args.hidden_trunk,
        "n_E": n_E,
        "conv_channels": [128,256,256],
        "d_model": args.hidden_trunk,
        "nhead": 8,
        "enc_layers": 3,
        "dec_layers": 3
    }

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    report: Dict[str, Dict] = {}
    # Process in batches of frames to limit memory
    batch_frames = args.batch_frames
    chunk_size = int(args.chunk_size)

    for model_name in model_names:
        if model_name not in MODEL_INFO:
            print(f"Warning: unknown model {model_name}, skipping.")
            continue
        print(f"Evaluating model: {model_name}")
        # find weight file
        weight_file = find_weight_file(args.models_dir, model_name, MODEL_INFO[model_name]['weight_pattern'])
        if weight_file is None:
            print(f"  No weight file found for {model_name} in {args.models_dir}/{model_name}. Skipping.")
            continue
        # import class and instantiate
        try:
            ModelClass = import_model_class(MODEL_INFO[model_name]['module'], MODEL_INFO[model_name]['class'])
        except Exception as e:
            print(f"  Failed to import class for {model_name}: {e}")
            continue

        # instantiate model with defaults; user can customize with CLI overrides
        model = build_model_instance(model_name, common_kwargs, device, n_channels)
        # load weights
        try:
            state = torch.load(weight_file, map_location=device)
            # state could be raw state_dict or full checkpoint
            if isinstance(state, dict) and any(k.startswith("model") or k.startswith("model_state") for k in state.keys()):
                # heuristic: find model_state_dict
                candidates = [v for k,v in state.items() if 'model' in k and isinstance(v, dict)]
                if candidates:
                    sd = candidates[0]
                elif 'model_state_dict' in state:
                    sd = state['model_state_dict']
                else:
                    # fallback: assume entire dict is state_dict
                    sd = state
            else:
                sd = state
            model.load_state_dict(sd)
        except Exception as e:
            print(f"  Error loading weights from {weight_file}: {e}")
            # try load assuming plain state_dict
            try:
                model.load_state_dict(state)
            except Exception as e2:
                print("  Failed to load state_dict:", e2)
                continue

        model.to(device)
        model.eval()
        # Try torch.compile if available for faster inference
        try:
            model = torch.compile(model)
        except Exception:
            pass

        # Prepare arrays to accumulate predictions and truths
        n_eval = len(eval_indices)
        preds_all = np.zeros((n_eval, n_nodes, n_channels), dtype=np.float32)
        truths_all = np.zeros((n_eval, n_nodes, n_channels), dtype=np.float32)

        # Batch over frames
        idx_pos = 0
        with torch.no_grad():
            for bi in range(0, n_eval, batch_frames):
                batch_idxs = eval_indices[bi:bi+batch_frames]
                branch_np, target_np = prepare_branch_and_trunk_for_model(batch_idxs, outputs, obs_idx, E_indices, scaler)
                # branch_np: (B, branch_dim), target_np: (B, n_nodes, n_channels)
                B = branch_np.shape[0]
                truths_all[idx_pos:idx_pos+B] = target_np  # still normalized if scaler provided: prepare returns normalized when scaler is not None
                # Convert branch to torch
                branch_batch = torch.tensor(branch_np, dtype=torch.float32, device=device)
                # If model expects obs_seq (seq2seq/transformer), prepare obs_seq
                if model_name in ("seq2seq", "transformer"):
                    # obs_seq shape (B, n_obs, obs_feat_dim) where obs_feat_dim = 3 + n_E
                    n_obs = len(obs_idx)
                    obs_strain = branch_np.reshape(B, n_obs, n_E)  # note: branch_np already normalized if scaler provided
                    coords_obs = trunk_coords[obs_idx].astype(np.float32)
                    coords_obs_tiled = np.broadcast_to(coords_obs, (B, n_obs, 3))
                    obs_seq = np.concatenate([coords_obs_tiled, obs_strain], axis=-1)  # (B, n_obs, 3+n_E)
                    obs_seq_t = torch.tensor(obs_seq, dtype=torch.float32, device=device)
                    # For transformer/seq2seq, we pass obs_seq and trunk chunk to model.
                    # Use chunked_predict wrapper that handles models expecting (obs_seq, trunk)
                    # we'll create a model-specific wrapper below
                    def model_chunk_predict(branch_t, trunk_chunk_t):
                        # branch_t not used directly; we use obs_seq_t global closure
                        return model(obs_seq_t, trunk_chunk_t)
                    # chunked inference over trunk nodes
                    pred_batch = None
                    if n_nodes <= chunk_size:
                        # direct full forward
                        pred_batch = model(obs_seq_t, torch.tensor(trunk_coords.astype(np.float32), device=device)).cpu().numpy()
                    else:
                        # chunked
                        preds_chunks = []
                        trunk_np = trunk_coords.astype(np.float32)
                        for start in range(0, n_nodes, chunk_size):
                            end = min(n_nodes, start+chunk_size)
                            trunk_chunk = torch.tensor(trunk_np[start:end], dtype=torch.float32, device=device)
                            out_chunk = model(obs_seq_t, trunk_chunk)  # (B, chunk, Q)
                            preds_chunks.append(out_chunk.cpu().numpy())
                        pred_batch = np.concatenate(preds_chunks, axis=1)  # (B, n_nodes, Q)
                else:
                    # models accepting (branch, trunk)
                    # trunk_coords full tensor (n_nodes,3)
                    if n_nodes <= chunk_size:
                        trunk_t = torch.tensor(trunk_coords.astype(np.float32), device=device)
                        pred_t = model(branch_batch, trunk_t)  # (B, n_nodes, Q)
                        pred_batch = pred_t.cpu().numpy()
                    else:
                        # chunked
                        pred_batch = chunked_predict(model, branch_batch, trunk_coords, device, chunk_size)

                # pred_batch currently in normalized space if scaler provided (we produced normalized branch/target)
                if scaler is not None:
                    # outputs were normalized in prepare_branch_and_trunk... so pred_batch is normalized -> unnormalize
                    target_mean = scaler['target_mean']
                    target_std = scaler['target_std']
                    pred_batch = pred_batch * target_std[None, None, :] + target_mean[None, None, :]
                    truths_all[idx_pos:idx_pos+B] = target_np * target_std[None, None, :] + target_mean[None, None, :]
                else:
                    # truths already assigned
                    pass

                preds_all[idx_pos:idx_pos+B] = pred_batch
                idx_pos += B

        # compute metrics
        metrics = compute_metrics(truths_all, preds_all)
        report[model_name] = {
            "weight_file": weight_file,
            "n_eval_frames": n_eval,
            "metrics": metrics,
            "channels": channels
        }
        # save per-channel CSV
        per_chan = {
            "channel": channels,
            "mse": metrics["per_channel_mse"],
            "rmse": metrics["per_channel_rmse"],
            "mae": metrics["per_channel_mae"]
        }
        import csv
        csv_path = os.path.join(args.out_dir, f"{model_name}_per_channel.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.writer(cf)
            writer.writerow(["channel","mse","rmse","mae"])
            for ch, m1, m2, m3 in zip(per_chan["channel"], per_chan["mse"], per_chan["rmse"], per_chan["mae"]):
                writer.writerow([ch, m1, m2, m3])
        print(f"  Saved per-channel CSV to {csv_path}")

        # pretty print summary
        print(f"Model {model_name} summary: MSE={metrics['mse']:.6e}, RMSE={metrics['rmse']:.6e}, MAE={metrics['mae']:.6e}")

    # write JSON report
    with open(args.out_report, 'w', encoding='utf-8') as jf:
        json.dump(report, jf, indent=2)
    print("Wrote JSON report to", args.out_report)
    # print table
    print("\nSummary table:")
    print("{:15s} {:>12s} {:>12s} {:>12s}".format("Model","MSE","RMSE","MAE"))
    for name, info in report.items():
        m = info["metrics"]
        print("{:15s} {:12.6e} {:12.6e} {:12.6e}".format(name, m["mse"], m["rmse"], m["mae"]))

if __name__ == "__main__":
    main()