# RNN/train.py
import os, argparse, time, numpy as np
from torch.utils.tensorboard import SummaryWriter
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from RNN.model import NodeRNN
from dataloader import load_data_dir
from torch.cuda.amp import autocast, GradScaler

def train(args):
    trunk_coords, outputs, channels, obs_idx, E_indices, scaler, _ = load_data_dir(args.data_dir)
    n_frames, n_nodes, n_channels = outputs.shape
    branch_dim = len(obs_idx) * len(E_indices)
    if scaler is None: raise RuntimeError("scaler.npz missing")
    bmean, bstd = scaler['branch_mean'], scaler['branch_std']
    tmean, tstd = scaler['target_mean'], scaler['target_std']

    idx = np.arange(n_frames); np.random.seed(12345); np.random.shuffle(idx)
    n_val = max(1, int(args.val_frac * n_frames)); val_idx = idx[:n_val].tolist(); train_idx = idx[n_val:].tolist()

    class FrameDS(torch.utils.data.Dataset):
        def __init__(self, indices):
            self.indices = indices
        def __len__(self): return len(self.indices)
        def __getitem__(self,i):
            frame = outputs[self.indices[i]]
            obs = frame[obs_idx][:, E_indices].astype(np.float32).reshape(-1)
            obs = (obs - bmean)/bstd
            target = (frame.astype(np.float32) - tmean[None,:]) / tstd[None,:]
            return obs, target

    train_ds = FrameDS(train_idx); val_ds = FrameDS(val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers)

    device = torch.device(args.device)
    model = NodeRNN(branch_in=branch_dim, trunk_in=3, branch_embed=args.hidden_branch, lstm_hidden=args.hidden_trunk, Q=n_channels).to(device)
    try: model = torch.compile(model)
    except: pass

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(opt, 'min', factor=args.reduce_factor, patience=args.reduce_patience, min_lr=args.min_lr)
    criterion = nn.MSELoss()
    scaler_amp = GradScaler(enabled=(device.type=='cuda'))
    trunk_tensor = torch.tensor(trunk_coords.astype(np.float32), device=device)
    writer = SummaryWriter(log_dir=os.path.join(args.save_dir,'logs_rnn'))
    os.makedirs(args.save_dir, exist_ok=True)

    best_val = float('inf'); no_imp = 0
    for epoch in range(1, args.epochs+1):
        model.train(); tloss=0.; cnt=0; t0=time.time()
        for b_np, t_np in train_loader:
            b = b_np.to(device); t = t_np.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(device.type=='cuda')):
                pred = model(b, trunk_tensor)
                loss = criterion(pred, t)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(opt); scaler_amp.update()
            tloss += loss.item()*b.shape[0]; cnt += b.shape[0]
        train_loss = tloss/ max(1,cnt)
        # val
        model.eval(); vloss=0.; vcnt=0
        with torch.no_grad(), autocast(enabled=(device.type=='cuda')):
            for b_np, t_np in val_loader:
                b = b_np.to(device); t = t_np.to(device)
                pred = model(b, trunk_tensor)
                loss = criterion(pred, t)
                vloss += loss.item()*b.shape[0]; vcnt += b.shape[0]
        val_loss = vloss/max(1,vcnt)
        scheduler.step(val_loss)
        writer.add_scalar('loss/train', train_loss, epoch); writer.add_scalar('loss/val', val_loss, epoch)
        print(f"[RNN] Epoch {epoch} train {train_loss:.6e} val {val_loss:.6e} time {time.time()-t0:.1f}")
        if val_loss < best_val - args.min_delta:
            best_val = val_loss; no_imp = 0
            torch.save(model.state_dict(), os.path.join(args.save_dir,'rnn_best.pth'))
        else:
            no_imp += 1
        if no_imp >= args.patience: break
    torch.save(model.state_dict(), os.path.join(args.save_dir,'rnn_final.pth')); writer.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument('--data_dir',default='data'); p.add_argument('--save_dir',default='models_saved/RNN')
    p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch_size',type=int,default=8); p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--hidden_branch',type=int,default=256); p.add_argument('--hidden_trunk',type=int,default=512)
    p.add_argument('--val_frac',type=float,default=0.1); p.add_argument('--patience',type=int,default=20); p.add_argument('--min_delta',type=float,default=1e-6)
    p.add_argument('--reduce_factor',type=float,default=0.5); p.add_argument('--reduce_patience',type=int,default=5); p.add_argument('--min_lr',type=float,default=1e-6)
    p.add_argument('--weight_decay',type=float,default=1e-6); p.add_argument('--device',default=('cuda' if torch.cuda.is_available() else 'cpu')); p.add_argument('--num_workers',type=int,default=4)
    args=p.parse_args(); os.environ['PYTHONPATH']=os.getcwd(); train(args)