import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class CarDataset(Dataset):
    """
    Custom PyTorch Dataset for Car Price Prediction.
    """
    def __init__(self, dataframe: pd.DataFrame, target_col: str = 'Selling_Price'):
        """
        Args:
            dataframe (pd.DataFrame): Processed dataframe containing features and target.
            target_col (str): Name of the target column.
        """
        if target_col not in dataframe.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")

        # Separate features and target
        self.X = dataframe.drop(columns=[target_col]).values
        self.y = dataframe[target_col].values

        # Convert to PyTorch tensors
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32).view(-1, 1) # Shape (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
