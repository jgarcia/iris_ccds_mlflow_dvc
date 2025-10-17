# Model Visualizations

## Overview

This document describes the visualization suite for the Iris classification models. All visualizations are generated using `iris/plots.py` and saved to `reports/figures/`.

The visualization suite includes:
1. **Confusion Matrices** - Model prediction accuracy breakdown
2. **ROC Curves** - Classification performance with AUC scores
3. **Feature Importance** - Which features matter most (Random Forest)
4. **Model Comparisons** - Side-by-side performance metrics

---

## Quick Start

### Generate All Visualizations

```bash
poetry run python -m iris.plots generate-all
```

This creates 11 high-quality PNG files in `reports/figures/`:
- 3 individual confusion matrices + 1 combined
- 3 individual ROC curves + 1 combined
- 1 feature importance plot
- 2 model comparison charts

---

## Individual Commands

### 1. Confusion Matrices

```bash
poetry run python -m iris.plots confusion-matrices
```

**Generates:**
- `confusion_matrix_logistic_regression.png` - Baseline model errors
- `confusion_matrix_svm_rbf.png` - SVM performance breakdown
- `confusion_matrix_random_forest.png` - Random Forest predictions
- `confusion_matrices_comparison.png` - All three side-by-side

**What it shows:**
- Diagonal = correct predictions
- Off-diagonal = misclassifications
- Color intensity = frequency

**Key Insights:**
- All models: Perfect Setosa classification (10/10)
- Logistic Regression: 2 errors (versicolor ↔ virginica confusion)
- SVM & Random Forest: 1 error each (same versicolor → virginica)
- Consistent error pattern confirms EDA findings

---

### 2. ROC Curves

```bash
poetry run python -m iris.plots roc-curves
```

**Generates:**
- `roc_curve_logistic_regression.png` - Baseline ROC/AUC
- `roc_curve_svm_rbf.png` - SVM classification curves
- `roc_curve_random_forest.png` - Random Forest performance
- `roc_curves_comparison.png` - All models side-by-side

**What it shows:**
- True Positive Rate vs False Positive Rate
- AUC (Area Under Curve) for each class
- Closer to top-left = better performance
- Dashed line = random classifier

**Key Insights:**
- All models: Near-perfect Setosa separation (AUC ≈ 1.000)
- SVM: Best overall AUC scores across all classes
- Versicolor/Virginica: Slightly lower AUC due to feature overlap
- All models significantly outperform random classifier

---

### 3. Feature Importance

```bash
poetry run python -m iris.plots feature-importance
```

**Generates:**
- `feature_importance_random_forest.png` - Importance scores for all features

**What it shows:**
- Which features contribute most to predictions
- Horizontal bars = importance scores (0-1 scale)
- Sorted from most to least important

**Key Insights (Typical Results):**
- **Petal Length**: ~0.44 (most important)
- **Petal Width**: ~0.42 (very important)
- **Sepal Length**: ~0.10 (moderate)
- **Sepal Width**: ~0.04 (least important)

Confirms EDA finding: Petal measurements are strongest predictors!

---

### 4. Model Comparison

```bash
poetry run python -m iris.plots model-comparison
```

**Generates:**
- `model_comparison_metrics.png` - All 4 metrics (accuracy, precision, recall, F1)
- `model_comparison_accuracy.png` - Simple accuracy comparison

**What it shows:**
- Grouped bar chart comparing all models
- Value labels on each bar
- Improvement percentages vs baseline

**Key Insights:**
- SVM & Random Forest: 96.67% accuracy (+3.34% over baseline)
- Consistent performance across all metrics
- SVM slightly better generalization (no overfitting)

---

## Visualization Details

### Confusion Matrix Format

```
                 Predicted
              setosa  versicolor  virginica
Actual setosa     10           0          0
       versicolor  0           9          1
       virginica   0           0         10
```

**Reading the matrix:**
- Row = Actual class
- Column = Predicted class
- Perfect prediction: All values on diagonal
- Misclassification: Off-diagonal values

**Colors:**
- Darker blue = more samples
- White/light = fewer samples

---

### ROC Curve Interpretation

**Components:**
- **X-axis**: False Positive Rate (FPR) - lower is better
- **Y-axis**: True Positive Rate (TPR) - higher is better
- **AUC Score**: Area under curve (0.5 = random, 1.0 = perfect)

**Performance Thresholds:**
- AUC ≥ 0.90: Excellent
- AUC 0.80-0.90: Good
- AUC 0.70-0.80: Fair
- AUC < 0.70: Poor

**Our Results:**
- Setosa: AUC ≈ 1.000 (excellent)
- Versicolor: AUC ≈ 0.980 (excellent)
- Virginica: AUC ≈ 0.990 (excellent)

---

### Feature Importance Interpretation

**How it works:**
- Random Forest trains 200 decision trees
- Each split uses a feature to separate classes
- Importance = how much that feature improves separation
- Normalized to sum to 1.0

**Why Petal measurements dominate:**
1. Clear separation between species (from EDA)
2. High correlation with species (0.96 for petal dimensions)
3. Minimal overlap in feature space
4. Consistent across all samples

---

## Customization

### Change Output Directory

```bash
poetry run python -m iris.plots generate-all --output-dir /path/to/custom/dir
```

### Generate Individual Plots

```python
from iris.plots import confusion_matrices, roc_curves

# Just confusion matrices
confusion_matrices()

# Just ROC curves
roc_curves()
```

---

## Use Cases

### 1. Presentations & Reports
- Use `confusion_matrices_comparison.png` for quick overview
- Use `model_comparison_accuracy.png` for executive summary
- Use `roc_curves_comparison.png` to show classification quality

### 2. Technical Documentation
- Include individual confusion matrices in model cards
- Add ROC curves to technical appendix
- Reference feature importance for model explainability

### 3. Model Selection
- Compare confusion matrices to see error patterns
- Check ROC curves for class-specific performance
- Verify feature importance aligns with domain knowledge

### 4. Stakeholder Communication
- Simple accuracy bar chart for non-technical audiences
- Confusion matrix to explain types of errors
- Feature importance to build trust in model

---

## Technical Specifications

**Image Format:** PNG
**Resolution:** 300 DPI (publication quality)
**Color Scheme:**
- Confusion matrices: Blues palette
- ROC curves: Default matplotlib colors
- Feature importance: Viridis colormap
- Comparisons: Custom color schemes

**Dependencies:**
- matplotlib >= 3.x
- seaborn >= 0.13.2
- scikit-learn >= 1.x
- numpy >= 1.x
- pandas >= 2.x

---

## Troubleshooting

### Models Not Found

```
ERROR: Model not found: models/svm_model.joblib
```

**Solution:** Train the missing model first:
```bash
poetry run python -m iris.modeling.train --model-type svm --c 10.0
```

### Test Data Not Found

```
ERROR: No such file: data/processed/test.csv
```

**Solution:** Run preprocessing:
```bash
poetry run python -m iris.dataset
```

### Permission Denied

```
ERROR: Permission denied: reports/figures/
```

**Solution:** Ensure the directory is writable or use a custom output directory:
```bash
poetry run python -m iris.plots generate-all --output-dir ~/my-plots
```

---

## Examples

### Example 1: Quick Model Overview

```bash
# Generate confusion matrices and accuracy comparison
poetry run python -m iris.plots confusion-matrices
poetry run python -m iris.plots model-comparison
```

Use these two plots in a presentation to show:
1. What errors the models make (confusion matrix)
2. Which model is best (accuracy comparison)

---

### Example 2: Detailed Analysis

```bash
# Generate everything
poetry run python -m iris.plots generate-all

# Review all plots in order:
# 1. Confusion matrices - understand error patterns
# 2. ROC curves - assess classification quality
# 3. Feature importance - verify model logic
# 4. Comparisons - final model selection
```

---

### Example 3: Feature Engineering Validation

```bash
# Before feature engineering
poetry run python -m iris.plots feature-importance
# Note current importances

# After adding new features (e.g., petal/sepal ratios)
poetry run python -m iris.modeling.train --model-type random_forest ...
poetry run python -m iris.plots feature-importance
# Compare to see if new features help
```

---

## Integration with MLflow

All visualizations complement MLflow experiment tracking:

**MLflow tracks:**
- Metrics (accuracy, precision, recall, F1)
- Parameters (C, n_estimators, max_depth)
- Model artifacts

**Visualizations add:**
- Visual comparison of models
- Per-class performance breakdown (ROC curves)
- Feature importance insights
- Error pattern analysis (confusion matrices)

**Workflow:**
1. Train models → MLflow logs metrics
2. Generate visualizations → Save to `reports/figures/`
3. Compare both → Make informed model selection
4. Add best plots to MLflow experiment as artifacts (optional)

---

## Best Practices

### 1. Generate After Each Model Training
```bash
# Train new model
poetry run python -m iris.modeling.train --model-type svm --c 10.0

# Immediately visualize
poetry run python -m iris.plots generate-all
```

### 2. Version Control Plots
- Commit visualizations to git
- Tag releases with visualization snapshots
- Include in model documentation

### 3. Compare Iterations
```bash
# Save current plots
cp -r reports/figures reports/figures_v1

# Make changes and retrain
...

# Generate new plots
poetry run python -m iris.plots generate-all

# Compare old vs new
diff reports/figures_v1 reports/figures
```

### 4. Automate in Pipeline
```yaml
# In dvc.yaml (optional future enhancement)
stages:
  train:
    ...
  visualize:
    cmd: poetry run python -m iris.plots generate-all
    deps:
      - iris/plots.py
      - models/
    outs:
      - reports/figures/
```

---

## Output Summary

**Total files generated:** 11 PNG images (~1.3 MB)

**Confusion Matrices (4 files):**
- Individual: 3 files (~85 KB each)
- Combined: 1 file (126 KB)

**ROC Curves (4 files):**
- Individual: 3 files (~140-145 KB each)
- Combined: 1 file (188 KB)

**Feature Importance (1 file):**
- Random Forest: 91 KB

**Model Comparisons (2 files):**
- All metrics: 130 KB
- Accuracy only: 107 KB

**Total storage:** 1.3 MB (negligible for git)

---

## Next Steps

- Add decision boundary plots (2D projections)
- Create learning curves (training vs validation)
- Add prediction confidence distributions
- Generate correlation heatmaps
- Create interactive plots with Plotly
- Build automated reporting pipeline
