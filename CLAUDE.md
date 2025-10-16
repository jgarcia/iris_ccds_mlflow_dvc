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

## Current Status

### Completed
- ✅ Project initialized with CCDS template
- ✅ Dependencies installed (DVC, MLflow, scikit-learn, etc.)
- ✅ Iris dataset downloaded to `data/raw/iris.csv`
- ✅ MLflow configured (mlruns directory present)
- ✅ nbautoexport configured for notebook versioning

### Next Steps
- ⬜ Set up DVC for data versioning
- ⬜ Create data preprocessing pipeline
- ⬜ Develop baseline ML model
- ⬜ Configure MLflow experiment tracking
- ⬜ Build training pipeline with MLflow logging
- ⬜ Create evaluation metrics and visualizations
- ⬜ Document model performance

---

## Git Status

**Current Branch**: main
**Status**: Clean working tree
**Recent Commits**:
- `08f9fc8` - Config mlflow and nbautoexport
- `70b4064` - Install dvc and mlflow
- `651ecd9` - Install requirements
- `930b3fd` - Initialize Project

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
