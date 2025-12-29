import torch
import numpy as np
import copy

def calculate_permutation_importance(model, dataset, feature_names, metric_fn, device='cpu'):
    """
    Calculate permutation feature importance.
    
    Args:
        model: Trained PyTorch model.
        dataset: A PyTorch Dataset or DataLoader (if small enough to fit in memory).
        feature_names: List of feature names.
        metric_fn: Function to calculate error (lower is better, e.g. MSE).
        
    Returns:
        dict: feature name -> importance score (increase in error)
    """
    model.eval()
    
    # Get all data as a batch
    # Assuming dataset is CarDataset which stores X and y
    if hasattr(dataset, 'X') and hasattr(dataset, 'y'):
        X_all = dataset.X
        y_all = dataset.y
    else:
        # Fallback if passed a loader or something else, but we designed CarDataset
        raise ValueError("Dataset must expose .X and .y tensors for this simple implementation.")

    with torch.no_grad():
        original_preds = model(X_all)
        baseline_score = metric_fn(y_all, original_preds).item()
    
    importances = {}
    
    for i, feature in enumerate(feature_names):
        # Create a copy of X with shuffled column i
        X_permuted = X_all.clone()
        permuted_idx = torch.randperm(X_all.size(0))
        X_permuted[:, i] = X_all[permuted_idx, i]
        
        with torch.no_grad():
            permuted_preds = model(X_permuted)
            permuted_score = metric_fn(y_all, permuted_preds).item()
            
        # Importance = Increase in error
        importances[feature] = permuted_score - baseline_score
        
    return importances
