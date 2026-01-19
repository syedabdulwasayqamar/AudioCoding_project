# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyAE(nn.Module):
    """
    Tiny frame-based autoencoder.
    Expects input shape (B, 1, T) where T ~ 160 (10 ms @16kHz).
    Designed for streaming (small receptive field).
    """
    def __init__(self, in_channels=1, hidden=64):
        super().__init__()
        # causal-ish convs (padding left) - here we use padding='same' for simplicity
        self.enc = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=9, stride=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
        )
        # bottleneck projection
        self.proj = nn.Sequential(
            nn.Conv1d(hidden, hidden//2, kernel_size=1),
            nn.ReLU(),
        )
        # decoder
        self.dec_proj = nn.Conv1d(hidden//2, hidden, kernel_size=1)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(hidden, hidden, kernel_size=7, stride=2, padding=3, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden, 1, kernel_size=9, stride=2, padding=4, output_padding=1),
            # final tanh to keep waveform in [-1,1]
            nn.Tanh()
        )

    def forward(self, x):
        # x: (B,1,T)
        z = self.enc(x)
        z = self.proj(z)
        z = self.dec_proj(z)
        out = self.dec(z)
        return out

def load_model(device='cpu'):
    m = TinyAE()
    m.to(device)
    m.eval()
    return m

if __name__ == "__main__":
    # quick shape test
    m = load_model()
    x = torch.randn(1,1,160)
    y = m(x)
    print(x.shape, '->', y.shape)
