from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd

class Agent(ABC):
    @abstractmethod
    def fit(self, train_blocks, features_long: pd.DataFrame, cfg: dict, device): ...
    @abstractmethod
    def build_monthly_weights(self, blocks, features_long: pd.DataFrame, cfg: dict, device) -> pd.DataFrame: ...
