# RNN/infer.py
import numpy as np, torch
from RNN.model import NodeRNN
from dataloader import load_data_dir

def infer(args):
    trunk_coords, outputs, channels, obs_idx, E_indices, scaler, _ = load_data_dir(args.data_dir)
    n_frames, n_nodes, n_channels = outputs.shape
    branch_dim = len(obs_idx)*len(E_indices)
    device = torch.device(args.device)
    model = NodeRNN(branch_in=branch_dim, trunk_in=3, branch_embed=args.hidden_branch, lstm_hidden=args.hidden_trunk, Q=n_channels)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device).eval()
    frame = outputs[args.frame_idx]
    obs = frame[obs_idx][:, E_indices].astype(np.float32).reshape(-1)
    if scaler:
        obs = (obs - scaler['branch_mean']) / scaler['branch_std']
    branch = torch.tensor(obs[None,:], device=device)
    trunk = torch.tensor(trunk_coords.astype(np.float32), device=device)
    with torch.no_grad():
        pred = model(branch, trunk).cpu().numpy()[0]
    if scaler:
        pred = pred * scaler['target_std'][None,:] + scaler['target_mean'][None,:]
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, f"pred_rnn_frame{args.frame_idx}.npy"), pred)
    print("Saved:", os.path.join(args.out_dir, f"pred_rnn_frame{args.frame_idx}.npy"))

if __name__=="__main__":
    import argparse, os
    p=argparse.ArgumentParser(); p.add_argument('--data_dir',default='data/train_data'); p.add_argument('--model_path',required=True)
    p.add_argument('--frame_idx',type=int,default=0); p.add_argument('--out_dir',default='preds/rnn'); p.add_argument('--hidden_branch',type=int,default=256)
    p.add_argument('--hidden_trunk',type=int,default=512); p.add_argument('--device',default=('cuda' if torch.cuda.is_available() else 'cpu'))
    args=p.parse_args(); os.environ['PYTHONPATH']=os.getcwd(); infer(args)