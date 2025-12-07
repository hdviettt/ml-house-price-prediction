# House Price Prediction using Machine Learning and Deep Learning

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)](https://tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-green.svg)](https://scikit-learn.org/)

A comprehensive comparative study of 13 machine learning models for housing price prediction, developed as part of the CIS051-3 Business Analytics course.

## Project Overview

This project implements and compares multiple predictive models for housing prices using a dataset of 545 residential properties. The study evaluates models across four families:

- **Linear Models**: OLS, Ridge, Lasso, ElasticNet, Polynomial Regression
- **Tree-based Models**: Decision Tree, Random Forest, AdaBoost, XGBoost, LightGBM
- **Neural Networks**: ANN (MLP), Wide & Deep, GMDH-like

### Key Finding

**OLS (Ordinary Least Squares) regression achieves the best performance** with Test R² = 0.679, outperforming more complex models including neural networks. This demonstrates that simpler models often generalize better on small datasets.

## Results Summary

| Rank | Model | Family | Test R² | Test RMSE |
|------|-------|--------|---------|-----------|
| 1 | OLS | Linear | 0.679 | 1,200,600 |
| 2 | Ridge | Linear | 0.679 | 1,200,689 |
| 3 | Polynomial | Linear | 0.679 | 1,200,689 |
| 4 | Lasso | Linear | 0.679 | 1,200,813 |
| 5 | ElasticNet | Linear | 0.675 | 1,208,649 |
| 6 | XGBoost | Tree-based | 0.641 | 1,269,529 |
| 7 | LightGBM | Tree-based | 0.612 | 1,319,351 |
| 8 | Random Forest | Tree-based | 0.602 | 1,337,334 |
| 9 | AdaBoost | Tree-based | 0.530 | 1,452,740 |
| 10 | Decision Tree | Tree-based | 0.424 | 1,608,191 |
| 11-13 | Neural Networks | Neural Network | < 0 | > 2,700,000 |

## Project Structure

```
house-price-prediction/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
│
├── data/
│   └── Housing.csv          # Dataset (545 records, 12 features)
│
├── src/
│   ├── run_analysis.py      # Main analysis script (all models)
│   ├── run_nn_improved.py   # Neural network experiments
│   └── generate_report.py   # Word report generator
│
├── docs/
│   ├── assignment-brief.md  # Course assignment requirements
│   ├── report-template.md   # Report template
│   └── GIAI_THICH_CHI_TIET.md  # Vietnamese explanation (for beginners)
│
├── output/
│   ├── figures/             # All visualizations (19 PNG files)
│   ├── model_results.csv    # Model performance metrics
│   ├── nn_results.csv       # Neural network experiment results
│   ├── summary.json         # Summary statistics
│   └── House_Price_Prediction_Report.docx  # Final report
│
└── assignment-notebook.ipynb  # Original Jupyter notebook
```

## Installation

### Prerequisites

- Python 3.10+
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/house-price-prediction.git
cd house-price-prediction
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Analysis

```bash
python src/run_analysis.py
```

This will:
- Load and preprocess the data
- Train all 13 models
- Generate 19 visualizations in `output/figures/`
- Save results to `output/model_results.csv`

### Run Neural Network Experiments

```bash
python src/run_nn_improved.py
```

### Generate Word Report

```bash
python src/generate_report.py
```

This creates `output/House_Price_Prediction_Report.docx` with all figures embedded.

## Dataset

The Housing dataset contains 545 residential property records:

### Features

| Feature | Type | Description |
|---------|------|-------------|
| area | Numeric | Total area in square feet |
| bedrooms | Numeric | Number of bedrooms (1-6) |
| bathrooms | Numeric | Number of bathrooms (1-4) |
| stories | Numeric | Number of stories (1-4) |
| parking | Numeric | Parking spaces (0-3) |
| mainroad | Binary | On main road (yes/no) |
| guestroom | Binary | Has guestroom (yes/no) |
| basement | Binary | Has basement (yes/no) |
| hotwaterheating | Binary | Has hot water heating (yes/no) |
| airconditioning | Binary | Has AC (yes/no) |
| prefarea | Binary | In preferred area (yes/no) |
| furnishingstatus | Categorical | furnished/semi-furnished/unfurnished |

### Target Variable
- **price**: Sale price of the property

## Methodology

### Data Preprocessing

1. **Log Transformation**: Applied to price and area to reduce skewness
2. **Winsorization**: Capped at 1st and 99th percentiles
3. **One-Hot Encoding**: For furnishing status
4. **Standardization**: For neural network training
5. **Train/Validation/Test Split**: 64%/16%/20%

### Evaluation Metrics

- **R² (R-squared)**: Proportion of variance explained
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

## Visualizations

The analysis generates 19 professional visualizations:

1. Numerical distributions
2. Log-transformed variables
3. Scatter plots (price vs features)
4. Correlation heatmap
5. Categorical variables vs price
6-7. Boxplots before/after winsorization
8. VIF analysis
9. Linear models comparison
10. OLS actual vs predicted
11. Tree-based models comparison
12-13. Feature importance (XGBoost, Random Forest)
14. Neural network models comparison
15. NN training history
16-17. Final comparison (RMSE, R²)
18. Train vs Test R² (overfitting analysis)
19. Model family summary

## Key Insights

1. **Simple models win on small data**: With only 545 samples, OLS outperforms complex alternatives
2. **Neural networks need big data**: All NN models failed (negative R²) due to insufficient data
3. **Log transformation is crucial**: Normalizes skewed price distribution
4. **Feature importance**: Area, bathrooms, and stories are the strongest predictors
5. **Minimal multicollinearity**: VIF values all below 2.0

## Requirements

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
tensorflow>=2.15.0
xgboost>=2.0.0
lightgbm>=4.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
python-docx>=1.0.0
scipy>=1.11.0
statsmodels>=0.14.0
```

