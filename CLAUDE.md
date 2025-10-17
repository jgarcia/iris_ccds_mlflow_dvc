# CLAUDE.md

## Project Overview

**Project Name**: iris_ccds_mlflow_dvc
**Description**: A spike project using the Cookiecutter Data Science (CCDS) template with the Iris dataset, integrating DVC for data versioning and MLflow for experiment tracking.

**Author**: Joel G Martinez
**License**: MIT
**Python Version**: ~3.10.0

---

## Project Structure

This project follows the Cookiecutter Data Science (CCDS) template structure:

- **data/** - Data directory with subdirectories for different data stages
  - `raw/` - Original, immutable data
  - `interim/` - Intermediate transformed data
  - `processed/` - Final, canonical datasets for modeling
  - `external/` - Third-party data sources

- **iris/** - Main Python package containing all source code
  - `config.py` - Configuration variables
  - `dataset.py` - Data downloading/generation scripts
  - `features.py` - Feature engineering code
  - `modeling/` - Model training and prediction code
  - `plots.py` - Visualization code

- **notebooks/** - Jupyter notebooks for exploration and analysis
- **models/** - Trained models and predictions
- **reports/** - Generated analysis outputs (HTML, PDF, etc.)
- **tests/** - Test files
- **docs/** - MkDocs documentation

---

## Key Technologies & Tools

### Data Science Stack
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms
- **matplotlib** - Visualization
- **seaborn (>=0.13.2)** - Statistical data visualization

### MLOps Tools
- **MLflow (>=3.5.0)** - Experiment tracking, model registry, and deployment
- **DVC (>=3.63.0)** - Data version control and pipeline management

### Development Tools
- **Poetry** - Dependency management and packaging
- **Jupyter/JupyterLab** - Interactive notebooks
- **nbautoexport (>=0.5.2)** - Automatic notebook export
- **pytest** - Testing framework
- **ruff** - Linting and formatting
- **loguru** - Logging
- **typer** - CLI building
- **python-dotenv** - Environment variable management

---

## Dataset

### Iris Dataset
**Source**: UCI Machine Learning Repository
**URL**: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
**Location**: `data/raw/iris.csv`

**Dataset Details**:
- **Rows**: 150 samples
- **Columns**: 5 (4 features + 1 target)
- **Features**:
  - `sepal_length` - Sepal length in cm
  - `sepal_width` - Sepal width in cm
  - `petal_length` - Petal length in cm
  - `petal_width` - Petal width in cm
- **Target**: `species`
  - Iris-setosa
  - Iris-versicolor
  - Iris-virginica

**Download Date**: 2025-10-16

---

## EDA Findings

### Key Insights from Exploratory Data Analysis

**Data Quality:**
- ✅ No missing values (150 complete records)
- ⚠️ **3 duplicate rows identified** (2 Iris-setosa, 1 Iris-virginica) - should be removed before modeling
- Perfectly balanced dataset: 50 samples per species (100% balance)

**Feature Analysis:**
- **Petal measurements** are the strongest predictors
  - Petal Length ↔ Petal Width correlation: **0.96** (nearly perfect)
  - Clear species separation based on petal size
- **Iris-setosa is linearly separable** from other species
  - Smallest petals (1.0-1.9 cm length, 0.1-0.6 cm width)
  - Expected near 100% classification accuracy
- **Versicolor and Virginica overlap** in feature space
  - Main source of classification errors will be between these two
  - Overlap especially in sepal measurements

**Correlations:**
- Strong positive: Petal Length ↔ Width (0.96), Sepal Length ↔ Petal Length (0.87)
- Weak/negative: Sepal Width shows negative correlation with petal measurements
- Sepal Width behaves differently from other features

**Modeling Recommendations:**
1. Remove 3 duplicate rows (147 samples remaining)
2. Apply feature scaling (StandardScaler or MinMaxScaler)
3. Use stratified train/test split (80/20 or 70/30)
4. Start with simple models: Logistic Regression, SVM, Decision Tree
5. Expected performance: **>95% accuracy**
6. Use k-fold cross-validation (k=5 or k=10) due to small dataset

---

## Model Results

### Baseline Model: Logistic Regression

**Model Configuration:**
- Algorithm: Logistic Regression (multinomial, lbfgs solver)
- Regularization: C=1.0 (inverse strength)
- Random State: 42
- Max Iterations: 1000

**Training Data:**
- Train: 117 samples (80%)
- Test: 30 samples (20%)
- Features: sepal_length, sepal_width, petal_length, petal_width (StandardScaler applied)

**Performance Metrics:**
- **Test Accuracy: 93.33%**
- **Test Precision: 93.33%** (macro avg)
- **Test Recall: 93.33%** (macro avg)
- **Test F1 Score: 93.33%** (macro avg)

**Per-Class Performance:**
| Species | Precision | Recall | F1-Score | Support |
|---------|-----------|--------|----------|---------|
| Iris-setosa | 1.00 | 1.00 | 1.00 | 10 |
| Iris-versicolor | 0.90 | 0.90 | 0.90 | 10 |
| Iris-virginica | 0.90 | 0.90 | 0.90 | 10 |

**Confusion Matrix:**
```
                 Predicted
              setosa  versicolor  virginica
Actual setosa     10           0          0
       versicolor  0           9          1
       virginica   0           1          9
```

**Key Findings:**
- ✅ Iris-setosa: Perfect classification (100% accuracy) - confirms EDA prediction
- ⚠️ Versicolor/Virginica confusion: 2 errors total (as predicted from EDA)
  - 1 versicolor misclassified as virginica
  - 1 virginica misclassified as versicolor
- Model performs slightly below target (93.33% vs 95% expected)
- Room for improvement with other algorithms or hyperparameter tuning

**MLflow Tracking:**
- Experiment: `iris_classification`
- Run ID: `2f3a647d84b14642a3b5b2cdb19a767e`
- Run Name: `baseline_logistic_regression`
- Model Registry: `iris_logistic_regression` v1
- Tags: stage=baseline, model_family=linear, dataset=iris
- Artifacts: model.pkl, classification_report.txt, MLmodel, conda.yaml, requirements.txt

**Files:**
- Model: `models/logistic_regression_model.joblib`
- Report: `models/classification_report.txt`
- Scaler: `data/processed/scaler.joblib`

---

## Current Status

### Completed
- ✅ Project initialized with CCDS template
- ✅ Dependencies installed (DVC, MLflow, scikit-learn, seaborn, etc.)
- ✅ Iris dataset downloaded to `data/raw/iris.csv`
- ✅ MLflow configured (mlruns directory present)
- ✅ nbautoexport configured for notebook versioning
- ✅ DVC initialized and iris.csv tracked
- ✅ EDA completed with comprehensive analysis (notebook: `1.0-jgm-initial-data-exploration.ipynb`)
- ✅ Data preprocessing pipeline created (`iris/dataset.py`)
  - Removed 3 duplicate rows (147 samples)
  - Stratified 80/20 train/test split (117 train, 30 test)
  - StandardScaler applied (fit on train, transform test)
  - Processed data tracked with DVC
- ✅ Baseline model trained with MLflow tracking
  - Logistic Regression (multinomial, lbfgs solver)
  - Test Accuracy: 93.33%
  - Model registered: `iris_logistic_regression` v1
  - All metrics, parameters, and artifacts logged

### Next Steps
- ⬜ Create DVC pipeline for reproducibility (`dvc.yaml`)
- ⬜ Try additional models (SVM, Random Forest) to improve performance
- ⬜ Create prediction/inference script (`iris/modeling/predict.py`)
- ⬜ Add visualizations (confusion matrix, ROC curves)
- ⬜ Set up model versioning and deployment workflow

---

## Git Status

**Current Branch**: main
**Recent Commits**:
- `73d7308` - Build baseline Logistic Regression model with MLflow tracking
- `5a80fe8` - Create data preprocessing pipeline
- `9812130` - Update CLAUDE.md with EDA findings and progress
- `a21c552` - Add comprehensive EDA analysis and conclusions
- `39fe201` - Initial data exploration
- `1e2f86b` - Set up DVC for data versioning and track iris dataset

---

## Configuration Files

### pyproject.toml
- Uses Poetry for dependency management
- Configured with ruff for linting (line length: 99)
- Import sorting enabled with isort
- Package name: `iris`

### Environment
- `.env` file present for environment variables
- `.gitignore` configured for Python projects

---

## Notes

This is a **spike/exploratory project** focused on:
1. Understanding the integration between CCDS, DVC, and MLflow
2. Establishing best practices for ML experiment tracking
3. Creating a reproducible ML pipeline for the Iris classification problem

The Iris dataset serves as a simple, well-understood problem for validating the toolchain and workflow.
