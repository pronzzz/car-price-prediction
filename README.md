# Car Price Prediction (PyTorch) 🚗💰

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

A production-oriented Machine Learning pipeline to predict used car prices using PyTorch. This project emphasizes **robust engineering**, **clean architecture**, and **model interpretability** over simple notebook experiments.

## 🚀 Features

- **Clean Architecture 🏗️**: Modular code structure (`data`, `features`, `datasets`, `models`, `training`, `evaluation`).
- **Advanced Feature Engineering 🛠️**: Vehicle age calculation, robust categorical encoding, and normalization.
- **PyTorch Pipeline 🔥**: Custom `Dataset`, `DataLoader`, and regression Neural Network implementation.
- **Interpretability 🧠**: Permutation feature importance to understand market drivers (e.g., why individual sellers sell cheaper).
- **Deployment Ready 📦**: Designed as a Python package structure, not a monolithic script.

## 📂 Project Structure

```
car-price-prediction/
├── data/               # Raw and processed data storage
├── preprocessing/      # Data cleaning and sanitary checks
├── features/           # Feature engineering & transformation logic
├── datasets/           # Custom PyTorch Dataset classes
├── models/             # Neural Network architectures (RegressionNet)
├── training/           # Training loops with validation & early stopping
├── evaluation/         # Metrics, plots, and interpretability analysis
├── utils/              # Helper utilities
├── main.py             # Pipeline entry point
├── requirements.txt    # Project dependencies
├── LICENSE             # MIT License
└── GUIDE.md            # Detailed usage guide
```

## 📊 Performance & Insights

The model goes beyond simple prediction to provide business insights:

- **Accuracy**: Achieved a Test MAE of **~0.91 Lakhs** and RMSE of **~1.64**.
- **Key Market Drivers**:
    - **Seller Type**: Individual sellers consistently list lower prices than dealers.
    - **Original Price**: The showroom price is the strongest predictor of resale value.
    - **Fuel Type**: Diesel cars tend to retain higher value.
    - **Age**: Depreciation curves are effectively captured.

<p align="center">
  <img src="evaluation/actual_vs_predicted.png" alt="Actual vs Predicted Prices" width="600">
</p>

## 🛠️ Setup & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/pronzzz/car-price-prediction.git
   cd car-price-prediction
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline**:
   ```bash
   python main.py
   ```

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
