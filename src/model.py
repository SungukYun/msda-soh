"""CNN+BiGRU encoder, source regressors, and discharge-wise attention."""

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(channels, 64, 5, stride=2), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(64, 64, 5, stride=2), nn.ReLU(), nn.MaxPool1d(2))
        self.gru = nn.GRU(channels, 128, batch_first=True, bidirectional=True)

    def forward(self, x):
        conv = self.conv(x.transpose(1, 2)).transpose(1, 2).flatten(1)
        _, state = self.gru(x)
        return torch.cat((conv, state.transpose(0, 1).flatten(1)), dim=1)


def prediction_head(width, outputs):
    return nn.Sequential(nn.Linear(width, 640), nn.ReLU(), nn.BatchNorm1d(640, eps=1e-3), nn.Dropout(0.5),
                         nn.Linear(640, 320), nn.ReLU(), nn.BatchNorm1d(320, eps=1e-3), nn.Dropout(0.5),
                         nn.Linear(320, outputs))


class MSDA(nn.Module):
    def __init__(self, channels=5):
        super().__init__()
        self.encoder = Encoder(channels)
        width = 7 * 64 + 2 * 128
        self.heads = nn.ModuleList(prediction_head(width, 1) for _ in range(2))
        self.domain = prediction_head(width, 3)
        self.attention = nn.Sequential(nn.Linear(2 * width, 128), nn.ReLU(), nn.Linear(128, 1), nn.Sigmoid())
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for name, weight in self.encoder.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(weight)
            elif "weight_hh" in name:
                nn.init.orthogonal_(weight.T)
            else:
                nn.init.zeros_(weight)

    def weights(self, source_means, features):
        src = source_means.unsqueeze(0).expand(len(features), -1, -1)
        current = features.unsqueeze(1).expand(-1, 2, -1)
        scores = self.attention(torch.cat((src, current), dim=2)).squeeze(2)
        return scores / (scores.sum(dim=1, keepdim=True) + 1e-8)

    def regress(self, features):
        return torch.cat([head(features) for head in self.heads], dim=1)


@torch.no_grad()
def predict(model, source_means, x):
    feat = model.encoder(x)
    return model.regress(feat), model.weights(source_means, feat)[:, 1]
