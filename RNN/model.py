# RNN/model.py
import torch
import torch.nn as nn

class BranchEncoder(nn.Module):
    def __init__(self, in_dim, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
            nn.GELU()
        )
    def forward(self, x): return self.net(x)

class NodeRNN(nn.Module):
    def __init__(self, branch_in, trunk_in=3, branch_embed=128, lstm_hidden=512, lstm_layers=2, Q=6):
        super().__init__()
        self.branch_enc = BranchEncoder(branch_in, hidden=branch_embed*2, out_dim=branch_embed)
        self.lstm = nn.LSTM(input_size=trunk_in + branch_embed, hidden_size=lstm_hidden, num_layers=lstm_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(lstm_hidden, lstm_hidden//2), nn.GELU(), nn.Linear(lstm_hidden//2, Q))
    def forward(self, branch_flat, trunk_coords):
        B = branch_flat.shape[0]; n_nodes = trunk_coords.shape[0]
        branch_emb = self.branch_enc(branch_flat)  # (B,embed)
        branch_rep = branch_emb.unsqueeze(1).expand(-1, n_nodes, -1)
        coords_rep = trunk_coords.unsqueeze(0).expand(B, -1, -1).to(branch_flat.device)
        inp = torch.cat([coords_rep, branch_rep], dim=-1)
        out, _ = self.lstm(inp)
        return self.head(out)