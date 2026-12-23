import torch
from torch import nn


class NeuralEstimator(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 2, 3, padding=1),
        )

    def forward(self, h_ls, no):
        h = h_ls.reshape(h_ls.shape[0], *h_ls.shape[-2:])
        snr_plane = torch.full_like(h.real, 0.0) + torch.log10(torch.as_tensor(no, dtype=h.real.dtype).clamp_min(1e-9))
        x = torch.stack([h.real, h.imag, snr_plane], dim=1)
        delta = self.net(x)
        out = torch.complex(h.real + delta[:, 0], h.imag + delta[:, 1])
        return out.reshape(h_ls.shape)
