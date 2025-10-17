# Iris Model Predictions

## Overview

This document describes how to use the trained Iris classification models to make predictions on new data.

The prediction pipeline (`iris/modeling/predict.py`) provides three main features:
1. **Single Prediction** - Predict the species of a single iris flower
2. **Batch Prediction** - Predict species for multiple flowers from a CSV file
3. **List Models** - View all available trained models

---

## Prerequisites

- Trained models in `models/` directory
- Fitted scaler in `data/processed/scaler.joblib`
- Poetry environment activated

---

## Usage

### 1. List Available Models

View all trained models and their details:

```bash
poetry run python -m iris.modeling.predict list-models
```

**Output:**
```
Available Models:

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ Model File                       ┃    Size ┃         Modified ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ logistic_regression_model.joblib │ 0.00 MB │ 2025-10-17 02:28 │
│ random_forest_model.joblib       │ 0.32 MB │ 2025-10-17 02:44 │
│ svm_model.joblib                 │ 0.00 MB │ 2025-10-17 02:44 │
└──────────────────────────────────┴─────────┴──────────────────┘
```

---

### 2. Single Flower Prediction

Predict the species of a single iris flower using its measurements.

**Command Format:**
```bash
poetry run python -m iris.modeling.predict predict-single <sepal_length> <sepal_width> <petal_length> <petal_width>
```

**Example 1: Iris-setosa (small petals)**
```bash
poetry run python -m iris.modeling.predict predict-single 5.1 3.5 1.4 0.2
```

**Output:**
```
Prediction Result:
  Species: Iris-setosa

Class Probabilities:
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Class           ┃     Probability ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ Iris-setosa     │ 0.9702 (97.02%) │
│ Iris-versicolor │  0.0165 (1.65%) │
│ Iris-virginica  │  0.0133 (1.33%) │
└─────────────────┴─────────────────┘
```

**Example 2: Iris-virginica (large petals)**
```bash
poetry run python -m iris.modeling.predict predict-single 6.3 2.9 5.6 1.8
```

**Output:**
```
Prediction Result:
  Species: Iris-virginica

Class Probabilities:
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Class           ┃     Probability ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ Iris-setosa     │  0.0074 (0.74%) │
│ Iris-versicolor │  0.0238 (2.38%) │
│ Iris-virginica  │ 0.9687 (96.87%) │
└─────────────────┴─────────────────┘
```

**Using a Different Model:**
```bash
poetry run python -m iris.modeling.predict predict-single 5.1 3.5 1.4 0.2 \
  --model-path models/random_forest_model.joblib
```

---

### 3. Batch Prediction from CSV

Predict species for multiple flowers from a CSV file.

**Input CSV Format:**

The CSV file must contain these columns (in any order):
- `sepal_length` - Sepal length in cm (numeric)
- `sepal_width` - Sepal width in cm (numeric)
- `petal_length` - Petal length in cm (numeric)
- `petal_width` - Petal width in cm (numeric)

**Example Input (`data/test_samples.csv`):**
```csv
sepal_length,sepal_width,petal_length,petal_width
5.1,3.5,1.4,0.2
6.3,2.9,5.6,1.8
5.7,2.8,4.1,1.3
4.9,3.0,1.4,0.2
6.7,3.1,5.6,2.4
5.5,2.4,3.8,1.1
```

**Command (Display Only):**
```bash
poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv
```

**Output:**
```
                               Prediction Results
┏━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Sample ┃      Sepal ┃      Sepal ┃     Petal ┃      Petal ┃ Predicted Species ┃           ┃
┃        ┃     Length ┃      Width ┃    Length ┃      Width ┃                   ┃Confidence ┃
┡━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ 1      │       5.10 │       3.50 │      1.40 │       0.20 │ Iris-setosa       │    97.02% │
│ 2      │       6.30 │       2.90 │      5.60 │       1.80 │ Iris-virginica    │    96.87% │
│ 3      │       5.70 │       2.80 │      4.10 │       1.30 │ Iris-versicolor   │    96.58% │
│ 4      │       4.90 │       3.00 │      1.40 │       0.20 │ Iris-setosa       │    96.81% │
│ 5      │       6.70 │       3.10 │      5.60 │       2.40 │ Iris-virginica    │    98.71% │
│ 6      │       5.50 │       2.40 │      3.80 │       1.10 │ Iris-versicolor   │    96.78% │
└────────┴────────────┴────────────┴───────────┴────────────┴───────────────────┴───────────┘
```

**Command (Save to File):**
```bash
poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv \
  --output-path data/predictions.csv
```

**Output CSV Format (`data/predictions.csv`):**
```csv
sepal_length,sepal_width,petal_length,petal_width,predicted_species,confidence,prob_Iris-setosa,prob_Iris-versicolor,prob_Iris-virginica
5.1,3.5,1.4,0.2,Iris-setosa,0.9702,0.9702,0.0165,0.0133
6.3,2.9,5.6,1.8,Iris-virginica,0.9687,0.0074,0.0238,0.9687
5.7,2.8,4.1,1.3,Iris-versicolor,0.9658,0.0078,0.9658,0.0264
...
```

The output includes:
- **Original features** - All input measurements
- **predicted_species** - The predicted class
- **confidence** - Highest probability score
- **prob_Iris-setosa** - Probability of being Iris-setosa
- **prob_Iris-versicolor** - Probability of being Iris-versicolor
- **prob_Iris-virginica** - Probability of being Iris-virginica

**Using a Different Model:**
```bash
poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv \
  --model-path models/logistic_regression_model.joblib \
  --output-path data/predictions_logistic.csv
```

**Hide Probabilities:**
```bash
poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv \
  --no-probabilities
```

---

## Command Reference

### predict-single

Make a prediction for a single iris flower.

**Arguments:**
- `sepal_length` (required) - Sepal length in cm
- `sepal_width` (required) - Sepal width in cm
- `petal_length` (required) - Petal length in cm
- `petal_width` (required) - Petal width in cm

**Options:**
- `--model-path PATH` - Path to trained model (default: `models/svm_model.joblib`)
- `--scaler-path PATH` - Path to fitted scaler (default: `data/processed/scaler.joblib`)

---

### predict-csv

Make predictions on a CSV file containing iris measurements.

**Arguments:**
- `input_path` (required) - Path to input CSV file

**Options:**
- `--output-path PATH` - Path to save predictions CSV (optional)
- `--model-path PATH` - Path to trained model (default: `models/svm_model.joblib`)
- `--scaler-path PATH` - Path to fitted scaler (default: `data/processed/scaler.joblib`)
- `--probabilities` / `--no-probabilities` - Show prediction probabilities (default: true)

---

### list-models

List all available trained models in the models directory.

**No arguments or options required.**

---

## Input Validation

The prediction pipeline performs comprehensive validation:

1. **Required Features** - Ensures all 4 features are present
2. **Missing Values** - Checks for null/NaN values
3. **Data Types** - Verifies all features are numeric
4. **Preprocessing** - Applies the same StandardScaler used during training

If validation fails, you'll see a clear error message:

```bash
# Missing feature
ERROR: Missing required features: {'petal_width'}

# Non-numeric value
ERROR: Feature 'sepal_length' must be numeric

# Missing value
ERROR: Input data contains missing values
```

---

## Model Selection

By default, predictions use the **SVM model** (`svm_model.joblib`), which is our recommended model due to:
- 96.67% test accuracy
- Best balance of accuracy and generalization
- No overfitting

You can use any trained model with the `--model-path` option:

| Model | Accuracy | Use Case |
|-------|----------|----------|
| `svm_model.joblib` | 96.67% | **Production** (recommended) |
| `random_forest_model.joblib` | 96.67% | Feature importance analysis |
| `logistic_regression_model.joblib` | 93.33% | Fast, interpretable baseline |

---

## Examples

### Real-World Measurements

**Example 1: Typical Iris-setosa**
```bash
poetry run python -m iris.modeling.predict predict-single 4.9 3.1 1.5 0.1
# Expected: Iris-setosa with high confidence
```

**Example 2: Typical Iris-versicolor**
```bash
poetry run python -m iris.modeling.predict predict-single 5.9 3.0 4.2 1.5
# Expected: Iris-versicolor with high confidence
```

**Example 3: Typical Iris-virginica**
```bash
poetry run python -m iris.modeling.predict predict-single 7.2 3.2 6.0 1.8
# Expected: Iris-virginica with high confidence
```

**Example 4: Borderline Case (Versicolor/Virginica)**
```bash
poetry run python -m iris.modeling.predict predict-single 6.0 2.7 5.1 1.6
# Expected: Lower confidence, might predict either species
```

---

## Integration Examples

### Python Script Integration

```python
import joblib
import pandas as pd
from iris.config import MODELS_DIR, PROCESSED_DATA_DIR

# Load model and scaler
model = joblib.load(MODELS_DIR / "svm_model.joblib")
scaler = joblib.load(PROCESSED_DATA_DIR / "scaler.joblib")

# Prepare data
data = pd.DataFrame({
    'sepal_length': [5.1],
    'sepal_width': [3.5],
    'petal_length': [1.4],
    'petal_width': [0.2]
})

# Scale and predict
data_scaled = scaler.transform(data)
prediction = model.predict(data_scaled)[0]
probabilities = model.predict_proba(data_scaled)[0]

print(f"Predicted species: {prediction}")
print(f"Confidence: {probabilities.max():.2%}")
```

---

## Troubleshooting

### Model Not Found
```
ERROR: Model file not found: models/svm_model.joblib
```
**Solution:** Train the model first using:
```bash
poetry run python -m iris.modeling.train --model-type svm --c 10.0
```

### Scaler Not Found
```
ERROR: Scaler file not found: data/processed/scaler.joblib
```
**Solution:** Run the preprocessing pipeline:
```bash
poetry run python -m iris.dataset
```

### CSV Format Error
```
ERROR: Missing required features: {'petal_width'}
```
**Solution:** Ensure your CSV has all required columns:
- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`

---

## Performance Notes

- **Model Loading:** ~0.5-1 second (loaded once per session)
- **Single Prediction:** ~0.01 seconds
- **Batch Prediction:** ~0.001 seconds per sample
- **SVM Model Size:** ~24 KB
- **Random Forest Model Size:** ~327 KB

---

## Next Steps

- Deploy as REST API using FastAPI
- Create web interface with Streamlit
- Add batch prediction via API
- Implement model versioning
- Add prediction logging and monitoring
