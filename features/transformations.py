import pandas as pd
import numpy as np
from datetime import datetime

def add_vehicle_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert 'Year' to 'Vehicle_Age'.
    """
    # Assuming the dataset is from 2018 (common for this specific dataset) to avoid negative ages or weird stats if we use 2024.
    # However, to be robust for *new* data, we should use the current year.
    # But for this specific static dataset, if we strictly use 2025, the ages might look large (e.g. 7-15 years).
    # Let's dynamically determine the reference year as max(Year) in the dataset if it's < current_year, 
    # effectively 'freezing' the dataset in time, OR simply use current year.
    # The user prompt says "Vehicle age from year".
    
    # We will use the current year for a real-world system logic.
    current_year = datetime.now().year
    
    # If the dataset contains future years (unlikely), handle it.
    df['Vehicle_Age'] = current_year - df['Year']
    
    # Drop Year as it's now redundant and collinear
    df = df.drop('Year', axis=1)
    return df

def apply_log_transform(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Apply log transformation to skewed numerical features.
    """
    for col in columns:
        if col in df.columns:
            # Add 1 to avoid log(0) if values can be 0 (though we filtered >0 prices)
            # But Selling_Price is our target. 
            # Note: Usually we transform target separately or during training loss (MSLE).
            # But here we can transform input features like 'Kms_Driven'.
            pass # Skipping for now based on user request "Log transformation of price (optional)"
                 # We will handle target scaling in the dataset/model part or just leave it for now.
    return df

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode categorical variables.
    """
    # Columns to encode: Fuel_Type, Seller_Type, Transmission
    # We use get_dummies with drop_first=True to avoid dummy variable trap
    
    categorical_cols = ['Fuel_Type', 'Seller_Type', 'Transmission']
    
    # Ensure columns exist
    valid_cols = [c for c in categorical_cols if c in df.columns]
    
    df = pd.get_dummies(df, columns=valid_cols, drop_first=True)
    
    # Drop Car_Name for now as it's high cardinality.
    if 'Car_Name' in df.columns:
        df = df.drop('Car_Name', axis=1)
        
    return df

def normalize_features(df: pd.DataFrame, target_col: str = 'Selling_Price') -> pd.DataFrame:
    """
    Normalize numerical features (Min-Max or Standard).
    For neural networks, Standardization (Mean 0, Std 1) is usually preferred.
    Excluding target column.
    """
    # Select numerical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
        
    # We apply MinMax scaling roughly to [0,1] or Standard scaling.
    # Let's do simple MinMax for now to keep things positive (ReLU friendly) 
    # or Standard for better convergence.
    # Let's stick to simple normalization: values / max or (x - min)/(max - min)
    
    for col in numeric_cols:
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val - min_val > 0:
            df[col] = (df[col] - min_val) / (max_val - min_val)
            
    return df

def feature_engineering_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run full feature engineering pipeline.
    """
    df = add_vehicle_age(df)
    df = encode_categoricals(df)
    # df = apply_log_transform(df, ['Kms_Driven']) # Optional
    df = normalize_features(df)
    
    # Force boolean columns to int/float for PyTorch
    # get_dummies might create booleans in newer pandas
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(float)
            
    return df
