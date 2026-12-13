"""Mixture of Deep SVDD spheres on the benign flows; the sphere distances are extra inputs of XGBoost.

One encoder and one centre per benign cluster (the clusters come from k-means, training/encoders.py). It has no alert
threshold of its own: XGBoost decides.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class SVDDEncoder(nn.Module):
    """input_dim -> 256 -> 128 -> embed_dim, L2-normalised; no bias in the last layer."""

    def __init__(self, input_dim: int, embed_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, embed_dim, bias=False),
        )

    def forward(self, x):
        z = self.net(x)
        return nn.functional.normalize(z, dim=1)


class MixtureSVDD:
    """K independent spheres, each around one benign cluster."""

    def __init__(self, K: int, input_dim: int, embed_dim: int = 64,
                 nu: float = 0.1, lr: float = 1e-3, epochs: int = 30,
                 batch_size: int = 2048):
        self.K = K
        self.nu = nu  # share of the training flows allowed outside the sphere
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.encoders = [SVDDEncoder(input_dim, embed_dim) for _ in range(K)]
        self.centers = [None] * K
        self.radii = [None] * K

    def _init_center(self, encoder, loader):
        """Mean embedding of the cluster."""
        encoder.eval()
        zs = []
        with torch.no_grad():
            for (xb,) in loader:
                zs.append(encoder(xb))
        c = torch.cat(zs).mean(0)
        c[(c.abs() < 1e-6)] = 1e-6
        return c.detach()

    def fit(self, X_clusters: list[np.ndarray]):
        """X_clusters: one array of flows per sphere."""
        for k in range(self.K):
            print(f"\n-- Training SVDD sphere {k + 1}/{self.K}  (n={len(X_clusters[k]):,}) --")
            X_k = torch.tensor(X_clusters[k], dtype=torch.float32)
            loader = DataLoader(
                TensorDataset(X_k), batch_size=self.batch_size, shuffle=True, drop_last=False
            )

            encoder = self.encoders[k]
            optimizer = optim.Adam(encoder.parameters(), lr=self.lr, weight_decay=1e-5)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

            init_loader = DataLoader(
                TensorDataset(X_k), batch_size=self.batch_size, shuffle=False, drop_last=False
            )
            c = self._init_center(encoder, init_loader)
            self.centers[k] = c

            best_loss = float("inf")
            for epoch in range(self.epochs):
                encoder.train()
                epoch_loss = 0.0
                for (xb,) in loader:
                    z = encoder(xb)
                    # mean squared distance + hinge on the flows beyond the (1 - nu) quantile
                    dist = ((z - c) ** 2).sum(dim=1)
                    loss = dist.mean() + (1 / self.nu) * torch.relu(
                        dist - dist.quantile(1 - self.nu)
                    ).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                scheduler.step()
                avg = epoch_loss / len(loader)
                if avg < best_loss:
                    best_loss = avg
                if (epoch + 1) % 5 == 0:
                    print(f"  Epoch {epoch + 1:3d}/{self.epochs}  loss={avg:.6f}")

            # radius: (1 - nu) quantile of the distances; stored, not used as a feature
            radius_loader = DataLoader(
                TensorDataset(X_k), batch_size=self.batch_size, shuffle=False, drop_last=False
            )
            encoder.eval()
            dists = []
            with torch.no_grad():
                for (xb,) in radius_loader:
                    z = encoder(xb)
                    dists.append(((z - c) ** 2).sum(dim=1))
            all_dists = torch.cat(dists)
            self.radii[k] = torch.quantile(all_dists, 1 - self.nu).item()
            print(f"  Radius R_{k} = {self.radii[k]:.6f}")

    def all_sphere_distances(self, X_np: np.ndarray) -> np.ndarray:
        """Squared distance of every row to every centre, shape [n, K]."""
        X_t = torch.tensor(X_np, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t), batch_size=4096, shuffle=False)
        all_dists = []
        for k in range(self.K):
            self.encoders[k].eval()
            c = self.centers[k]
            dists_k = []
            with torch.no_grad():
                for (xb,) in loader:
                    z = self.encoders[k](xb)
                    dists_k.append(((z - c) ** 2).sum(dim=1).cpu().numpy())
            all_dists.append(np.concatenate(dists_k))
        return np.stack(all_dists, axis=1)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        for k, enc in enumerate(self.encoders):
            torch.save(enc.state_dict(), f"{path}/encoder_{k}.pt")
        np.save(f"{path}/centers.npy", [c.cpu().numpy() for c in self.centers])
        np.save(f"{path}/radii.npy", self.radii)
        print(f"SVDD saved to '{path}/'")

    def load(self, path: str):
        centers_np = np.load(f"{path}/centers.npy")
        self.radii = list(np.load(f"{path}/radii.npy"))
        for k, enc in enumerate(self.encoders):
            enc.load_state_dict(torch.load(f"{path}/encoder_{k}.pt", map_location="cpu", weights_only=True))
            self.centers[k] = torch.tensor(centers_np[k], dtype=torch.float32)
        print(f"SVDD loaded from '{path}/'")
