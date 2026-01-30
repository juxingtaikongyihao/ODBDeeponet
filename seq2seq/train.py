# seq2seq/train.py
import time
from torch.utils.tensorboard import SummaryWriter
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from seq2seq.model import Seq2SeqLSTM
from dataloader import load_data_dir
from torch.cuda.amp import autocast, GradScaler

def train(args):
    trunk_coords, outputs, channels, obs_idx, E_indices, scaler, _ = load_data_dir(args.data_dir)
    n_frames, n_nodes, n_channels = outputs.shape
    obs_feat_dim = 3 + len(E_indices)
    if scaler is None: raise RuntimeError("scaler.npz missing")
    bmean, bstd = scaler['branch_mean'], scaler['branch_std']; tmean, tstd = scaler['target_mean'], scaler['target_std']
    idx = np.arange(n_frames); np.random.seed(12345); np.random.shuffle(idx)
    n_val = max(1, int(args.val_frac * n_frames)); val_idx = idx[:n_val].tolist(); train_idx = idx[n_val:].tolist()

    class DS(torch.utils.data.Dataset):
        def __init__(self, indices): self.indices = indices
        def __len__(self): return len(self.indices)
        def __getitem__(self,i):
            frame = outputs[self.indices[i]]
            obs_strain = frame[obs_idx][:, E_indices].astype(np.float32)
            coords_obs = trunk_coords[obs_idx].astype(np.float32)
            obs_seq = np.concatenate([coords_obs, obs_strain], axis=1).astype(np.float32)
            # flatten for normalization: normalize only the strain part using branch mean/std
            branch_flat = obs_strain.reshape(-1).astype(np.float32)
            branch_flat = (branch_flat - bmean)/bstd
            # reconstruct normalized obs_strain for input to encoder
            obs_strain_norm = (obs_strain.reshape(-1) - bmean) / bstd
            obs_seq_norm = np.concatenate([coords_obs.reshape(-1), obs_strain_norm]).reshape(len(obs_idx), obs_feat_dim)
            target = (frame.astype(np.float32) - tmean[None,:]) / tstd[None,:]
            return obs_seq_norm, target

    train_loader = DataLoader(DS(train_idx), batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.num_workers)
    val_loader = DataLoader(DS(val_idx), batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)

    device = torch.device(args.device)
    model = Seq2SeqLSTM(obs_feat_dim=obs_feat_dim, enc_hidden=args.hidden_branch, dec_hidden=args.hidden_trunk, Q=n_channels).to(device)
    try: model = torch.compile(model)
    except: pass
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(opt, 'min', factor=args.reduce_factor, patience=args.reduce_patience, min_lr=args.min_lr, verbose=True)
    criterion = nn.MSELoss(); scaler_amp = GradScaler(enabled=(device.type=='cuda'))
    trunk_tensor = torch.tensor(trunk_coords.astype(np.float32), device=device)
    writer = SummaryWriter(os.path.join(args.save_dir,'logs_seq2seq')); os.makedirs(args.save_dir, exist_ok=True)

    best_val = float('inf'); noimp=0
    for epoch in range(1, args.epochs+1):
        model.train(); tloss=0; cnt=0; t0=time.time()
        for obs_seq_np, t_np in train_loader:
            obs_seq = obs_seq_np.to(device); target = t_np.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type=='cuda')):
                pred = model(obs_seq, trunk_tensor)
                loss = criterion(pred, target)
            scaler_amp.scale(loss).backward(); scaler_amp.step(opt); scaler_amp.update()
            tloss += loss.item()*obs_seq.shape[0]; cnt += obs_seq.shape[0]
        train_loss = tloss/max(1,cnt)
        model.eval(); vloss=0; vcnt=0
        with torch.no_grad(), autocast(enabled=(device.type=='cuda')):
            for obs_seq_np, t_np in val_loader:
                obs_seq = obs_seq_np.to(device); target = t_np.to(device)
                pred = model(obs_seq, trunk_tensor)
                loss = criterion(pred, target)
                vloss += loss.item()*obs_seq.shape[0]; vcnt += obs_seq.shape[0]
        val_loss = vloss/max(1,vcnt); scheduler.step(val_loss)
        writer.add_scalar('loss/train', train_loss, epoch); writer.add_scalar('loss/val', val_loss, epoch)
        print(f"[Seq2Seq] Epoch {epoch} train {train_loss:.6e} val {val_loss:.6e} time {time.time()-t0:.1f}")
        if val_loss < best_val - args.min_delta: best_val=val_loss; torch.save(model.state_dict(), os.path.join(args.save_dir,'seq2seq_best.pth')); noimp=0
        else: noimp+=1
        if noimp>=args.patience: break
    torch.save(model.state_dict(), os.path.join(args.save_dir,'seq2seq_final.pth')); writer.close()

if __name__=="__main__":
    import argparse, os, numpy as np
    p=argparse.ArgumentParser(); p.add_argument('--data_dir',default='data'); p.add_argument('--save_dir',default='models_saved/seq2seq')
    p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch_size',type=int,default=8); p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--hidden_branch',type=int,default=256); p.add_argument('--hidden_trunk',type=int,default=512)
    p.add_argument('--val_frac',type=float,default=0.1); p.add_argument('--patience',type=int,default=20); p.add_argument('--min_delta',type=float,default=1e-6)
    p.add_argument('--reduce_factor',type=float,default=0.5); p.add_argument('--reduce_patience',type=int,default=5); p.add_argument('--min_lr',type=float,default=1e-6)
    p.add_argument('--weight_decay',type=float,default=1e-6); p.add_argument('--device',default=('cuda' if torch.cuda.is_available() else 'cpu')); p.add_argument('--num_workers',type=int,default=4)
    args=p.parse_args(); os.environ['PYTHONPATH']=os.getcwd(); train(args)