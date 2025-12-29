import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from data.loader import load_data
from preprocessing.cleaner import clean_data
from features.transformations import feature_engineering_pipeline
from datasets.car_dataset import CarDataset
from models.regression_net import CarPriceNet
from training.trainer import train_model
from evaluation.metrics import evaluate_model, plot_predictions
from evaluation.interpretability import calculate_permutation_importance

def main():
    print("--- Car Price Prediction Pipeline ---")
    
    # 1. Load Data
    data_path = 'data/raw/car_data.csv'
    df = load_data(data_path)
    
    # 2. Preprocessing & Cleaning
    df_clean = clean_data(df)
    
    # 3. Feature Engineering
    df_transformed = feature_engineering_pipeline(df_clean)
    
    # Save feature names for interpretability
    target_col = 'Selling_Price'
    feature_names = [c for c in df_transformed.columns if c != target_col]
    print(f"Features ({len(feature_names)}): {feature_names}")
    
    # 4. Split Data (Train/Val/Test)
    # Using sklearn for splitting indices or dataframes
    train_df, test_df = train_test_split(df_transformed, test_size=0.2, random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42) # 0.2 of 0.8 = 0.16 total
    
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")
    
    # 5. Create Datasets and Loaders
    train_dataset = CarDataset(train_df, target_col=target_col)
    val_dataset = CarDataset(val_df, target_col=target_col)
    test_dataset = CarDataset(test_df, target_col=target_col)
    
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 6. Initialize Model
    input_dim = len(feature_names)
    model = CarPriceNet(input_dim)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 7. Train
    print("\nStarting Training...")
    model, train_loss, val_loss = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=200, patience=20)
    
    # 8. Evaluate
    print("\nEvaluating on Test Set...")
    y_true, y_pred = evaluate_model(model, test_loader)
    
    # Plot results
    plot_predictions(y_true, y_pred, save_path='evaluation/actual_vs_predicted.png')
    
    # 9. Interpretability
    print("\nAnalyzing Feature Importance (Permutation Importance)...")
    try:
        # Use simple MSE for importance metric
        mse_metric = lambda y, pred: torch.nn.functional.mse_loss(pred, y.view(-1, 1))
        
        # We need the full test set X and y for this
        # CarDataset exposes them
        importances = calculate_permutation_importance(model, test_dataset, feature_names, mse_metric)
        
        # Sort and print
        sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        print("\nTop 5 Important Features:")
        for name, score in sorted_importances[:5]:
            print(f"{name}: {score:.4f}")
            
    except Exception as e:
        print(f"Could not calculate feature importance: {e}")

    print("\nPipeline Complete.")

if __name__ == "__main__":
    main()
