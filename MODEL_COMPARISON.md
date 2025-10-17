# Model Comparison Report

## Iris Species Classification - Model Performance

### Summary

Three models were trained and evaluated on the Iris dataset with identical train/test splits (117 train, 30 test samples).

---

## Model Performance Comparison

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Training Accuracy |
|-------|--------------|---------------|-------------|---------|------------------|
| **Logistic Regression** | 93.33% | 93.33% | 93.33% | 93.33% | 95.73% |
| **SVM (RBF)** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | 97.44% |
| **Random Forest** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | **100.00%** |

### Winner: SVM & Random Forest (Tie)
Both SVM and Random Forest achieved **96.67% test accuracy**, beating the baseline Logistic Regression by **3.34%**.

---

## Detailed Analysis

### 1. Logistic Regression (Baseline)
**Configuration:**
- Solver: lbfgs
- C: 1.0
- Max Iterations: 1000

**Performance:**
- Test Accuracy: 93.33%
- Errors: 2/30 samples
  - 1 Versicolor → Virginica
  - 1 Virginica → Versicolor

**Confusion Matrix:**
```
              Predicted
           setosa  versi  virgin
Actual
  setosa     10      0      0
  versi       0      9      1
  virgin      0      1      9
```

**Analysis:**
- ✅ Perfect Setosa classification (100%)
- ⚠️ Versicolor/Virginica confusion (as predicted from EDA)
- Simple, interpretable model
- Fast training and inference

---

### 2. SVM with RBF Kernel
**Configuration:**
- Kernel: RBF
- C: 10.0
- Gamma: scale

**Performance:**
- Test Accuracy: **96.67%** 🏆
- Errors: 1/30 samples
  - 1 Versicolor → Virginica

**Confusion Matrix:**
```
              Predicted
           setosa  versi  virgin
Actual
  setosa     10      0      0
  versi       0      9      1
  virgin      0      0     10
```

**Analysis:**
- ✅ Perfect Setosa classification (100%)
- ✅ Perfect Virginica classification (100%)
- ⚠️ 1 Versicolor error (90% recall)
- **Reduced errors by 50% vs baseline**
- Excellent generalization (97.44% train vs 96.67% test)

**Why it works:**
- RBF kernel captures non-linear decision boundaries
- Higher C value (10.0) allows tighter fit without overfitting
- Well-suited for small, well-separated datasets

---

### 3. Random Forest (200 trees)
**Configuration:**
- N Estimators: 200
- Max Depth: 10
- N Jobs: -1 (parallel)

**Performance:**
- Test Accuracy: **96.67%** 🏆
- Errors: 1/30 samples
  - 1 Versicolor → Virginica

**Confusion Matrix:**
```
              Predicted
           setosa  versi  virgin
Actual
  setosa     10      0      0
  versi       0      9      1
  virgin      0      0     10
```

**Analysis:**
- ✅ Perfect Setosa classification (100%)
- ✅ Perfect Virginica classification (100%)
- ⚠️ 1 Versicolor error (90% recall)
- ⚠️ Signs of overfitting (100% train vs 96.67% test)
- **Same error pattern as SVM**

**Why it works:**
- Ensemble of 200 trees reduces variance
- Max depth of 10 provides good regularization
- Captures complex feature interactions

---

## Key Findings

### 1. **Consistent Error Pattern**
All three models struggle with the **same misclassification**:
- 1 Versicolor sample → predicted as Virginica

This confirms our EDA finding: Versicolor and Virginica overlap in feature space.

### 2. **Iris-setosa: Perfect Classification**
All models achieve **100% accuracy** on Iris-setosa (as predicted from EDA):
- Linearly separable from other species
- Distinct petal measurements

### 3. **Model Improvements**
- **Logistic Regression**: 93.33% (baseline)
- **SVM & Random Forest**: 96.67% (+3.34% improvement)
- **Error reduction**: 50% (2 errors → 1 error)

### 4. **Generalization**
- **Logistic Regression**: Best generalization (95.73% → 93.33%)
- **SVM**: Excellent generalization (97.44% → 96.67%)
- **Random Forest**: Shows overfitting (100% → 96.67%)

---

## Recommendations

### Production Deployment
**Recommended Model: SVM (RBF Kernel)**

**Reasons:**
1. ✅ **96.67% test accuracy** (tied for best)
2. ✅ **No overfitting** (97.44% train vs 96.67% test)
3. ✅ **Consistent performance** across metrics
4. ✅ **Small model size** (efficient for inference)
5. ✅ **Well-suited for small datasets**

### Alternative Choice
**Random Forest** is equally accurate but shows slight overfitting. Consider if:
- Feature importance analysis is needed
- Ensemble robustness is valued
- Model interpretability (via tree visualization) is important

### Further Improvements
To achieve >96.67% accuracy:
1. **Ensemble methods**: Combine SVM + Random Forest predictions
2. **Feature engineering**: Create petal/sepal ratios
3. **Cross-validation**: Use k-fold CV for more robust evaluation
4. **Hyperparameter tuning**: GridSearchCV for optimal params

---

## MLflow Experiment Tracking

All models logged to MLflow experiment: `iris_classification`

**Registered Models:**
- `iris_logistic_regression` v2
- `iris_svm` v1
- `iris_random_forest` v1

**View experiments:**
```bash
mlflow ui
# Navigate to http://localhost:5000
```

---

## Conclusion

We successfully improved model performance from **93.33% → 96.67%** by:
1. ✅ Adding SVM with RBF kernel
2. ✅ Adding Random Forest ensemble
3. ✅ Tuning hyperparameters (C=10.0 for SVM, 200 trees for RF)

**SVM is recommended for production** due to excellent accuracy without overfitting.

The remaining error (1 Versicolor→Virginica) is inherent to the dataset's feature overlap and may represent the model's theoretical limit without additional features.
