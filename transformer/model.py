# transformer/model.py
import torch, torch.nn as nn, math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0,d_model,2).float() * (-math.log(10000.0) / d_model))
        pe[:,0::2] = torch.sin(position*div_term); pe[:,1::2] = torch.cos(position*div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        L = x.size(1); return x + self.pe[:,:L,:]

class NodeTransformer(nn.Module):
    def __init__(self, obs_feat_dim, trunk_feat_dim=3, d_model=256, nhead=8, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512, Q=6):
        super().__init__()
        self.obs_lin = nn.Linear(obs_feat_dim, d_model)
        self.trunk_lin = nn.Linear(trunk_feat_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.head = nn.Linear(d_model, Q)
    def forward(self, obs_seq, trunk_coords):
        B = obs_seq.shape[0]
        src = self.pos(self.obs_lin(obs_seq))
        tgt = self.pos(self.trunk_lin(trunk_coords.unsqueeze(0).expand(B,-1,-1)))
        memory = self.encoder(src)
        out = self.decoder(tgt, memory)
        return self.head(out)