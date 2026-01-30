# transformer/infer.py
import numpy as np, torch
from transformer.model import NodeTransformer
from dataloader import load_data_dir

def infer(args):
    trunk_coords, outputs, channels, obs_idx, E_indices, scaler, _ = load_data_dir(args.data_dir)
    device = torch.device(args.device)
    obs_feat_dim = 3 + len(E_indices)
    model = NodeTransformer(obs_feat_dim=obs_feat_dim, trunk_feat_dim=3, d_model=args.hidden_trunk, nhead=args.nhead, num_encoder_layers=args.enc_layers, num_decoder_layers=args.dec_layers, Q=outputs.shape[2])
    model.load_state_dict(torch.load(args.model_path, map_location=device)); model.to(device).eval()
    frame = outputs[args.frame_idx]; obs_strain = frame[obs_idx][:, E_indices].astype(np.float32); coords_obs = trunk_coords[obs_idx].astype(np.float32)
    obs_seq = np.concatenate([coords_obs, obs_strain], axis=1).astype(np.float32)
    # normalize strain portion
    if scaler:
        bmean, bstd = scaler['branch_mean'], scaler['branch_std']
        obs_seq[:,3:] = (obs_seq[:,3:].reshape(-1) - bmean)/bstd
    obs_seq_t = torch.tensor(obs_seq[None,:,:], device=device)
    trunk_t = torch.tensor(trunk_coords.astype(np.float32), device=device)
    with torch.no_grad():
        pred = model(obs_seq_t, trunk_t).cpu().numpy()[0]
    if scaler:
        pred = pred * scaler['target_std'][None,:] + scaler['target_mean'][None,:]
    os.makedirs(args.out_dir, exist_ok=True); np.save(os.path.join(args.out_dir, f"pred_transformer_frame{args.frame_idx}.npy"), pred)
    print("Saved:", os.path.join(args.out_dir, f"pred_transformer_frame{args.frame_idx}.npy"))

if __name__=="__main__":
    import argparse, os
    p=argparse.ArgumentParser(); p.add_argument('--data_dir',default='data/train_data'); p.add_argument('--model_path',required=True)
    p.add_argument('--frame_idx',type=int,default=0); p.add_argument('--out_dir',default='preds/transformer'); p.add_argument('--hidden_trunk',type=int,default=256)
    p.add_argument('--nhead',type=int,default=8); p.add_argument('--enc_layers',type=int,default=3); p.add_argument('--dec_layers',type=int,default=3)
    p.add_argument('--device',default=('cuda' if torch.cuda.is_available() else 'cpu'))
    args=p.parse_args(); os.environ['PYTHONPATH']=os.getcwd(); infer(args)