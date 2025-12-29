import torch
import torch.nn as nn
import torch.nn.functional as F

class CarPriceNet(nn.Module):
    """
    A simple feed-forward neural network for regression.
    """
    def __init__(self, input_dim: int):
        super(CarPriceNet, self).__init__()
        
        # Architecture: 
        # Input -> Hidden 1 (64) -> ReLU -> Dropout -> Hidden 2 (32) -> ReLU -> Output (1)
        
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        self.dropout = nn.Dropout(0.2) # Regularization

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        # No activation function for the output layer (linear regression)
        x = self.fc3(x)
        return x
