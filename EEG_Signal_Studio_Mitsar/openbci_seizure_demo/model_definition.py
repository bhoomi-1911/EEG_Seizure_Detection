"""Exact inference architecture from hybrid_original_training.py."""
import torch
from torch import nn


class ChannelAgnosticEncoder(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64, feature_dim, 3, padding=1), nn.BatchNorm1d(feature_dim), nn.ReLU(),
        )

    def forward(self, x):
        b, c, t = x.shape
        feat = self.net(x.reshape(b * c, 1, t))
        _, fd, rt = feat.shape
        return feat.reshape(b, c, fd, rt).max(dim=1).values


class CNNBiLSTMTransformer(nn.Module):
    def __init__(self, feature_dim=64, lstm_hidden=64, transformer_heads=4,
                 transformer_layers=2, dropout=0.4, max_seq_len=64):
        super().__init__()
        self.encoder = ChannelAgnosticEncoder(feature_dim)
        self.bilstm = nn.LSTM(feature_dim, lstm_hidden, num_layers=1,
                              batch_first=True, bidirectional=True)
        model_dim = 2 * lstm_hidden
        self.position = nn.Parameter(torch.zeros(1, max_seq_len, model_dim))
        nn.init.normal_(self.position, mean=0, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=transformer_heads,
                                           dim_feedforward=4 * model_dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.final_norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Sequential(nn.Linear(model_dim, 64), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        seq = self.encoder(x).transpose(1, 2)
        seq, _ = self.bilstm(seq)
        if seq.size(1) > self.position.size(1):
            raise ValueError("Input exceeds positional capacity")
        seq = self.transformer(seq + self.position[:, :seq.size(1)])
        return self.classifier(self.final_norm(seq).mean(dim=1)).squeeze(-1)
