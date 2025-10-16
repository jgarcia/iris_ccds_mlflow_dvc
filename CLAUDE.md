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

## Current Status

### Completed
- ✅ Project initialized with CCDS template
- ✅ Dependencies installed (DVC, MLflow, scikit-learn, seaborn, etc.)
- ✅ Iris dataset downloaded to `data/raw/iris.csv`
- ✅ MLflow configured (mlruns directory present)
- ✅ nbautoexport configured for notebook versioning
- ✅ DVC initialized and iris.csv tracked
- ✅ EDA completed with comprehensive analysis (notebook: `1.0-jgm-initial-data-exploration.ipynb`)

### Next Steps
- ⬜ Create data preprocessing pipeline (remove duplicates, train/test split, scaling)
- ⬜ Develop baseline ML model with MLflow tracking
- ⬜ Create DVC pipeline for reproducibility
- ⬜ Build training pipeline with MLflow logging
- ⬜ Create evaluation metrics and visualizations
- ⬜ Document model performance

---

## Git Status

**Current Branch**: main
**Recent Commits**:
- `a21c552` - Add comprehensive EDA analysis and conclusions
- `39fe201` - Initial data exploration
- `1e2f86b` - Set up DVC for data versioning and track iris dataset
- `08f9fc8` - Config mlflow and nbautoexport
- `70b4064` - Install dvc and mlflow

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
