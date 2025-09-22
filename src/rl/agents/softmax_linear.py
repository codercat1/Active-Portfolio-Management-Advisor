import torch, torch.optim as optim
from src.rl.agents.base import Agent
from src.rl.policy import SoftmaxLinearPolicy
from src.rl.train import (  # using helpers
    train_epoch, build_monthly_weights,
)

class SoftmaxLinearAgent(Agent):
    def __init__(self, n_features:int, init_tau:float=2.0, lr:float=0.02, epochs:int=120,
                 train_cutoff:str="2020-12-31", risk_lambda:float=0.05):
        self.n_features=n_features; self.init_tau=init_tau
        self.lr=lr; self.epochs=epochs; self.train_cutoff=train_cutoff
        self.risk_lambda=risk_lambda
        self.policy=None

    def fit(self, train_blocks, features_long, cfg, device):
        self.policy = SoftmaxLinearPolicy(self.n_features, init_tau=self.init_tau).to(device)
        opt = optim.Adam(self.policy.parameters(), lr=self.lr)
        for ep in range(1, self.epochs+1):
            J, n = train_epoch(self.policy, opt, train_blocks, features_long, cfg, device,
                               risk_lambda=self.risk_lambda)
            if ep % 10 == 0 or ep == 1:
                print(f"[SoftmaxLinear] epoch {ep:3d} objective={J:.6f} steps={n}")

    def build_monthly_weights(self, blocks, features_long, cfg, device):
        return build_monthly_weights(self.policy, blocks, features_long, cfg, device)
