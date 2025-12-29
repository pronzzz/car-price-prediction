# 📖 Detailed Project Guide

This guide provides an in-depth look at the architecture, components, and extensibility of the **Car Price Prediction** system.

## 🧩 System Architecture

The project follows a standard production ML pipeline structure:

1.  **Data Ingestion (`data/`)**: 
    -   Raw CSV data is loaded from disk.
    -   *Extension*: Add SQL database connectors or API fetchers here.

2.  **Preprocessing (`preprocessing/`)**:
    -   Cleaning logic resides here.
    -   We explicitly handle missing values and filter biologically/physically impossible outliers (e.g., negative prices, 0 km driven for used cars).

3.  **Feature Engineering (`features/`)**:
    -   **Transformations**: We convert `Year` to `Vehicle_Age` because models understand "5 years old" better than "2018 vs 2023".
    -   **Encoding**: Categorical variables (`Fuel_Type`, `Transmission`) are one-hot encoded.
    -   **Scaling**: Numerical features are normalized to `[0, 1]` or standardized to `mean=0, std=1` to help the Neural Network converge faster.

4.  **Dataset (`datasets/`)**:
    -   `CarDataset`: A custom PyTorch `Dataset`. It converts Pandas DataFrames into PyTorch `FloatTensors`.
    -   This decoupling allows us to easily swap the backend data source without changing the training loop.

5.  **Model (`models/`)**:
    -   `CarPriceNet`: A Feed-Forward Neural Network (MLP).
    -   **Input**: `num_features`
    -   **Hidden Layers**: 64 -> 32 neurons with ReLU activation and Dropout for regularization.
    -   **Output**: 1 linear neuron (raw price).

## 🏃‍♂️ Training & Evaluation

The training process uses a **manual training loop** (`training/trainer.py`) rather than high-level wrappers like Skorch or Ignite. This provides maximum control over:
-   Gradient steps
-   Logging
-   Validation frequency
-   **Early Stopping**: We monitor validation loss and stop training if it doesn't improve for `patience` epochs, saving the best weights.

### Interpretability
We use **Permutation Feature Importance** (`evaluation/interpretability.py`).
*How it works*: We shuffle one feature column at a time (e.g., scramble "Mileage") and measure how much the model's error increases. High increase = High importance.

## 🔧 Extensibility

### How to use your own dataset?
1.  Place your CSV in `data/raw/`.
2.  Update `load_data` path in `main.py`.
3.  Ensure your column names match or update `preprocessing/cleaner.py` to map them.

### How to change the model?
1.  Edit `models/regression_net.py`.
2.  You can add more layers, change activation functions (e.g., to LeakyReLU), or increase dropout.

## ❓ FAQ

**Q: Why use PyTorch for simple regression?**
A: While XGBoost/RandomForest are great baselines, using PyTorch allows for:
-   Easy integration into larger deep learning systems.
-   Custom loss functions.
-   End-to-end differentiable pipelines.

**Q: The loss is NaN/Inf.**
A: Check your learning rate. It might be too high. Also, ensure your input features are normalized.

**Q: How do I improve accuracy?**
A: Try:
-   Collecting more data.
-   Hyperparameter tuning (learning rate, batch size, hidden units).
-   Ensembling multiple models.
