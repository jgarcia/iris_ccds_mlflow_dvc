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
- Latest Run ID: `d0eb81b66854430999c72fdd35347d82` (via DVC pipeline)
- Run Name: `baseline_logistic_regression`
- Model Registry: `iris_logistic_regression` v2 (latest)
- Tags: stage=baseline, model_family=linear, dataset=iris
- Artifacts: model.pkl, classification_report.txt, MLmodel, conda.yaml, requirements.txt

**Files:**
- Model: `models/logistic_regression_model.joblib`
- Report: `models/classification_report.txt`
- Scaler: `data/processed/scaler.joblib`

---

## DVC Pipeline

### Reproducible ML Workflow

**Pipeline Configuration:**
- `dvc.yaml` - Pipeline definition
- `params.yaml` - Centralized hyperparameter configuration
- `dvc.lock` - Dependency lock file with MD5 hashes

**Pipeline Stages:**

```
data/raw/iris.csv (DVC tracked)
         ↓
   [preprocess]
    ├─ Load raw data
    ├─ Remove duplicates
    ├─ Split train/test (stratified)
    └─ Apply StandardScaler
         ↓
   Outputs: train.csv, test.csv, scaler.joblib
         ↓
     [train]
    ├─ Load processed data
    ├─ Train Logistic Regression
    ├─ Evaluate on test set
    └─ Log to MLflow
         ↓
   Outputs: model.joblib, classification_report.txt
```

**Pipeline DAG:**
```
data/raw/iris.csv.dvc
         ↓
    preprocess
         ↓
      train
```

**Parameters (params.yaml):**
```yaml
preprocess:
  test_size: 0.2
  random_state: 42
  remove_duplicates: true
  scale_features: true

train:
  model_type: logistic_regression
  random_state: 42
  C: 1.0
  max_iter: 1000
  experiment_name: iris_classification
  run_name: baseline_logistic_regression
```

**Usage:**
```bash
# Reproduce entire pipeline
dvc repro

# View pipeline DAG
dvc dag

# Check pipeline status
dvc status

# Experiment with new parameters
# 1. Edit params.yaml
# 2. Run: dvc repro
# DVC automatically detects changes and re-runs affected stages!
```

**Key Features:**
- ✅ Automatic dependency tracking (code, data, parameters)
- ✅ Incremental execution (only re-runs changed stages)
- ✅ Reproducible across environments
- ✅ Parameter-driven experimentation
- ✅ Integrated with MLflow for experiment tracking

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
  - Identified 3 duplicates, analyzed correlations, class separability
  - Documented findings and recommendations
- ✅ Data preprocessing pipeline created (`iris/dataset.py`)
  - Removed 3 duplicate rows (147 samples)
  - Stratified 80/20 train/test split (117 train, 30 test)
  - StandardScaler applied (fit on train, transform test)
  - Scaler saved for inference
- ✅ Baseline model trained with MLflow tracking
  - Logistic Regression (multinomial, lbfgs solver)
  - Test Accuracy: 93.33%
  - Model registered: `iris_logistic_regression` v2
  - All metrics, parameters, and artifacts logged
- ✅ **DVC Pipeline created for full reproducibility**
  - `dvc.yaml`: 2-stage pipeline (preprocess → train)
  - `params.yaml`: Centralized parameter configuration
  - `dvc.lock`: Dependency tracking with MD5 hashes
  - Automatic detection of code/data/parameter changes
  - Incremental execution (only re-runs changed stages)

### Project Summary

**🎉 Complete End-to-End ML Pipeline Achieved!**

This project successfully demonstrates:
1. ✅ **Data Versioning** - DVC tracks all data with `.dvc` files
2. ✅ **Experiment Tracking** - MLflow logs all runs, parameters, metrics
3. ✅ **Reproducibility** - DVC pipeline automates entire workflow
4. ✅ **Collaboration** - Team can reproduce results with `dvc repro`
5. ✅ **Best Practices** - CCDS template, proper git workflow, documentation

**Quick Start for Team:**
```bash
git clone <repo>
dvc pull            # Get data from remote (if configured)
dvc repro           # Reproduce entire pipeline
mlflow ui           # View experiments at http://localhost:5000
```

### Potential Next Steps
- ⬜ Configure DVC remote storage (S3, GCS, Azure, etc.)
- ⬜ Try additional models (SVM, Random Forest) to beat 93.33%
- ⬜ Create prediction/inference script (`iris/modeling/predict.py`)
- ⬜ Add visualizations (confusion matrix plots, ROC curves)
- ⬜ Set up CI/CD for automated pipeline execution
- ⬜ Deploy model (MLflow serving, Docker, FastAPI)

---

## Git Status

**Current Branch**: main
**Recent Commits**:
- `a0808a0` - Create DVC pipeline for reproducible ML workflow
- `57f1183` - Update CLAUDE.md with preprocessing and baseline model results
- `73d7308` - Build baseline Logistic Regression model with MLflow tracking
- `5a80fe8` - Create data preprocessing pipeline
- `9812130` - Update CLAUDE.md with EDA findings and progress
- `a21c552` - Add comprehensive EDA analysis and conclusions

---

## Configuration Files

### pyproject.toml
- Uses Poetry for dependency management
- Configured with ruff for linting (line length: 99)
- Import sorting enabled with isort
- Package name: `iris`

### params.yaml (DVC Parameters)
- Centralized configuration for all pipeline parameters
- `preprocess`: test_size, random_state, remove_duplicates, scale_features
- `train`: model_type, C, max_iter, experiment_name, run_name

### dvc.yaml (Pipeline Definition)
- 2 stages: preprocess → train
- Dependencies: code files, data files, parameters
- Outputs: processed data, models, reports

### Environment
- `.env` file present for environment variables
- `.gitignore` configured for Python projects and MLflow artifacts

---

## Notes

### Project Goals (Achieved ✅)

This **spike/exploratory project** successfully achieved:
1. ✅ Understanding the integration between CCDS, DVC, and MLflow
2. ✅ Establishing best practices for ML experiment tracking
3. ✅ Creating a reproducible ML pipeline for the Iris classification problem

**Key Learnings:**
- DVC + MLflow integration works seamlessly
- Parameter-driven pipelines enable easy experimentation
- CCDS template provides excellent project structure
- Team collaboration enabled through git-tracked experiments

**Production-Ready Features:**
- Reproducible pipeline with `dvc repro`
- Experiment tracking with MLflow
- Version-controlled data with DVC
- Automated dependency management
- Parameter-driven configuration

The Iris dataset served as an ideal problem for validating this MLOps toolchain and workflow. The pipeline can now be adapted for more complex datasets and models.
