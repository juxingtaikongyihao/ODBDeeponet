# seq2seq/model.py
import torch, torch.nn as nn

class Seq2SeqLSTM(nn.Module):
    def __init__(self, obs_feat_dim, enc_hidden=256, enc_layers=2, dec_hidden=512, dec_layers=2, Q=6):
        super().__init__()
        self.encoder = nn.LSTM(input_size=obs_feat_dim, hidden_size=enc_hidden, num_layers=enc_layers, batch_first=True)
        self.enc2dec = nn.Linear(enc_hidden, dec_hidden)
        self.decoder = nn.LSTM(input_size=3, hidden_size=dec_hidden, num_layers=dec_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dec_hidden, dec_hidden//2), nn.GELU(), nn.Linear(dec_hidden//2, Q))
    def forward(self, obs_seq, trunk_coords):
        B = obs_seq.shape[0]; n_nodes = trunk_coords.shape[0]
        _, (h_n, c_n) = self.encoder(obs_seq)
        h_last = h_n[-1]
        dec_h0 = torch.tanh(self.enc2dec(h_last)).unsqueeze(0).repeat(self.decoder.num_layers,1,1)
        dec_c0 = torch.zeros_like(dec_h0)
        dec_in = trunk_coords.unsqueeze(0).expand(B,-1,-1).to(obs_seq.device)
        dec_out, _ = self.decoder(dec_in, (dec_h0, dec_c0))
        return self.head(dec_out)