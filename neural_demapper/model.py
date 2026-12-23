import torch
from torch import nn


class NeuralDemapper(nn.Module):
    def __init__(self, bits_per_symbol=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bits_per_symbol),
        )

    def forward(self, x_hat, no_eff):
        feats = torch.stack([x_hat.real, x_hat.imag, torch.log10(no_eff.clamp_min(1e-9))], dim=-1)
        return self.net(feats)
