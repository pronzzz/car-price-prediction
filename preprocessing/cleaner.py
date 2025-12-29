import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the car price dataset.
    
    Steps:
    1. Handle missing values.
    2. Remove duplicates.
    3. Filter out unreasonable outliers.
    """
    initial_shape = df.shape
    print(f"Initial shape: {initial_shape}")

    # 1. Missing Values
    if df.isnull().sum().any():
        print("Found missing values. Dropping rows with missing values.")
        df = df.dropna()

    # 2. Duplicates
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"Found {duplicates} duplicate rows. Removing them.")
        df = df.drop_duplicates()

    # 3. Outliers & Data Sanity
    # Selling Price and Present Price should be > 0
    # Kms Driven should be >= 0
    df = df[df['Selling_Price'] > 0]
    df = df[df['Present_Price'] > 0]
    df = df[df['Kms_Driven'] >= 0]

    # Explain why car price data is nonlinear and skewed
    # Comment: Car prices follow a power-law distribution. 
    # Depreciation is non-linear (fastest in first few years).
    # High-end cars (long tail) create skewness.
    
    print(f"Final shape after cleaning: {df.shape}")
    return df
