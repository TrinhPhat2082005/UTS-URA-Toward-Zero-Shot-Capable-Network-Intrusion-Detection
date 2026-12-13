"""Autoencoder of the benign flows; its latent vector and reconstruction error are extra inputs of XGBoost.

Encoder: input_dim -> 64 -> 32 -> bottleneck_dim
Decoder: bottleneck_dim -> 32 -> 64 -> input_dim

Trained on benign flows only (training/encoders.py). It has no alert threshold of its own: XGBoost decides.
"""
import torch
import torch.nn as nn


class BenignAutoencoder(nn.Module):
    def __init__(self, input_dim: int, bottleneck_dim: int = 16):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared error of every row."""
        x_hat, _ = self.forward(x)
        return ((x - x_hat) ** 2).mean(dim=1)
