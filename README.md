# Soft Voting Ensemble for Heart Disease Prediction

A machine learning project implementing soft voting ensemble with multiple classification models to predict heart disease.

## Project Overview

This project combines predictions from 8 different machine learning models using soft voting technique:
- **AdaBoost**
- **Decision Tree**
- **Gradient Boosting**
- **K-Nearest Neighbors (KNN)**
- **Logistic Regression**
- **Random Forest**
- **Support Vector Machine (SVM)**
- **XGBoost**

## Dataset

- **Source**: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Format**: CSV files (Cleveland and UCI versions)
- **Target**: Binary classification (presence/absence of heart disease)

## File Structure

### Core Scripts

#### `train_ensemble.py`
Main training script that:
- Loads pre-trained individual models from the `models/` directory
- Creates a soft voting ensemble
- Evaluates ensemble performance on test data
- Generates results and visualizations
- Exports results to Excel format

#### `soft_voting_ensemble.py`
Soft voting ensemble implementation with:
- Model loading with optional scaling
- Weighted soft voting predictions
- Comprehensive metrics calculation (Accuracy, Precision, Recall, F1-Score, ROC-AUC)
- Performance visualization (confusion matrix, ROC curves)
- Excel report generation with styled output

### Models Directory

Pre-trained individual models organized by algorithm:

```
models/
├── adaboost/           # AdaBoost classifier
├── decision_tree/      # Decision tree classifier
├── gradient_boosting/  # Gradient boosting classifier
├── knn/                # K-Nearest Neighbors
├── lr/                 # Logistic Regression
├── random_forest/      # Random Forest classifier
├── svm/                # Support Vector Machine
└── xgb/                # XGBoost classifier
```

Each model directory contains:
- Trained model (`.pkl`)
- Feature scaler (`.pkl`)

## Installation

### Requirements

- Python 3.8+
- See `requirements.txt` for dependencies

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run ensemble training and evaluation
python train_ensemble.py
```

## Output

Results are saved to `ensemble_results/` directory:
- Performance metrics (Excel format)
- Confusion matrices
- ROC curves
- Model weights configuration

## Dependencies

See [requirements.txt](requirements.txt) for complete list of packages and versions.

## Usage

```python
from soft_voting_ensemble import SoftVotingEnsemble

# Define models configuration
models_info = [
    {
        'name': 'Model Name',
        'model_path': 'path/to/model.pkl',
        'scaler_path': 'path/to/scaler.pkl',
        'weight': 1.0  # Optional: voting weight
    },
    # ... more models
]

# Create and use ensemble
ensemble = SoftVotingEnsemble(models_info)
ensemble.load_models()
ensemble.load_test_data(X_test, y_test)
predictions = ensemble.predict(X_test)
```

## Performance Metrics

The ensemble evaluates using:
- **Accuracy**: Overall prediction correctness
- **Precision**: Positive prediction accuracy (weighted average)
- **Recall**: True positive rate/Sensitivity (weighted average)
- **F1-Score**: Harmonic mean of Precision and Recall (weighted average)
- **ROC-AUC**: Area under the ROC curve for discriminative ability
- **Per-class metrics**: Detailed metrics for each class

## References
```
@misc{heart_disease_45,
  author       = {Janosi, Andras, Steinbrunn, William, Pfisterer, Matthias, and Detrano, Robert},
  title        = {{Heart Disease}},
  year         = {1989},
  howpublished = {UCI Machine Learning Repository},
  note         = {{DOI}: https://doi.org/10.24432/C52P4X}
}
```
```
@inproceedings{ha2026raids,
  title     = {An Optimized Soft Voting Ensemble Approach for Heart Disease Prediction},
  author    = {Ha, Manh-Hung and Tran, Tiep Quang and Nguyen, Son Minh and Le, Quan Minh},
  booktitle = {Responsible Artificial Intelligence and Data Science (EAI RAIDS 2026)},
  series    = {Springer LNICST, Vol. 728},
  year      = {2026},
  url       = {https://springer.com}
}
```
