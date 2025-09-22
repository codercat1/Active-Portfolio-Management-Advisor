# src/rl/policy.py
from __future__ import annotations
import torch
import torch.nn as nn

class SoftmaxLinearPolicy(nn.Module):
    """
    w_t = softmax( X_t @ theta / tau ), masked to available tickers.
    - X_t: [n_tickers, n_features]
    - theta: [n_features]
    - tau: temperature (>0) to control concentration
    """
    def __init__(self, n_features: int, init_tau: float = 1.0):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(n_features))
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))

    def forward(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # X: [N,F], mask: [N] (1=valid, 0=invalid)
        tau = torch.clamp(self.log_tau.exp(), min=1e-3, max=100.0)
        logits = (X @ self.theta) / tau
        # mask invalid tickers to large negative
        logits = logits + (mask == 0).float() * (-1e9)
        w = torch.softmax(logits, dim=0)  # [N]
        return w

class MLPPolicy(nn.Module):
    """
    Score each ticker with a small MLP, then softmax with temperature.
    X: [N,F] -> scores [N] -> softmax with tau; mask handled upstream.
    """
    def __init__(self, n_features: int, hidden: list[int] | None = None, init_tau: float = 1.0):
        super().__init__()
        hidden = hidden or [32]
        layers = []
        d = n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers += [nn.Linear(d, 1)]  # 1 score per row
        self.net = nn.Sequential(*layers)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))

    def forward(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tau = torch.clamp(self.log_tau.exp(), min=1e-3, max=100.0)
        logits = self.net(X).squeeze(-1) / tau           # [N]
        logits = logits + (mask == 0).float() * (-1e9)   # mask invalid rows
        return torch.softmax(logits, dim=0)
