from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import typer

from iris.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    # ---- PATHS ----
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv",
    model_output_dir: Path = MODELS_DIR,
    # ---- MODEL PARAMETERS ----
    model_type: str = "logistic_regression",
    max_iter: int = 1000,
    random_state: int = 42,
    C: float = 1.0,
    # ---- MLFLOW SETTINGS ----
    experiment_name: str = "iris_classification",
    run_name: str = "baseline_logistic_regression",
):
    """
    Train a baseline classification model on the Iris dataset with MLflow tracking.

    Args:
        train_path: Path to training data CSV
        test_path: Path to test data CSV
        model_output_dir: Directory to save trained model
        model_type: Type of model to train (default: logistic_regression)
        max_iter: Maximum iterations for LogisticRegression (default: 1000)
        random_state: Random seed for reproducibility (default: 42)
        C: Inverse of regularization strength (default: 1.0)
        experiment_name: MLflow experiment name (default: iris_classification)
        run_name: MLflow run name (default: baseline_logistic_regression)
    """
    logger.info("Starting model training pipeline...")

    # Create output directory
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # Set up MLflow
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow experiment: {experiment_name}")

    # Start MLflow run
    with mlflow.start_run(run_name=run_name) as run:
        logger.info(f"MLflow run ID: {run.info.run_id}")
        logger.info(f"MLflow run name: {run_name}")

        # 1. Load data
        logger.info(f"Loading training data from: {train_path}")
        train_df = pd.read_csv(train_path)
        logger.info(f"Loading test data from: {test_path}")
        test_df = pd.read_csv(test_path)

        # Separate features and target
        feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        target_column = 'species'

        X_train = train_df[feature_columns]
        y_train = train_df[target_column]
        X_test = test_df[feature_columns]
        y_test = test_df[target_column]

        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Features: {feature_columns}")

        # 2. Initialize model
        if model_type == "logistic_regression":
            logger.info("Initializing Logistic Regression model...")
            model = LogisticRegression(
                max_iter=max_iter,
                random_state=random_state,
                C=C,
                solver='lbfgs',
                multi_class='multinomial'
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        # Log parameters to MLflow
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("C", C)
        mlflow.log_param("solver", "lbfgs")
        mlflow.log_param("multi_class", "multinomial")
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("features", ",".join(feature_columns))

        # 3. Train model
        logger.info("Training model...")
        model.fit(X_train, y_train)
        logger.success("Model training complete!")

        # 4. Make predictions
        logger.info("Making predictions on test set...")
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # 5. Calculate metrics
        logger.info("Calculating metrics...")

        # Training metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        train_precision = precision_score(y_train, y_train_pred, average='macro')
        train_recall = recall_score(y_train, y_train_pred, average='macro')
        train_f1 = f1_score(y_train, y_train_pred, average='macro')

        # Test metrics
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred, average='macro')
        test_recall = recall_score(y_test, y_test_pred, average='macro')
        test_f1 = f1_score(y_test, y_test_pred, average='macro')

        # Log metrics to MLflow
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("train_precision", train_precision)
        mlflow.log_metric("train_recall", train_recall)
        mlflow.log_metric("train_f1", train_f1)

        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_precision", test_precision)
        mlflow.log_metric("test_recall", test_recall)
        mlflow.log_metric("test_f1", test_f1)

        # 6. Print results
        logger.info("\n" + "="*60)
        logger.info("TRAINING RESULTS")
        logger.info("="*60)
        logger.info(f"Training Accuracy:  {train_accuracy:.4f}")
        logger.info(f"Training Precision: {train_precision:.4f}")
        logger.info(f"Training Recall:    {train_recall:.4f}")
        logger.info(f"Training F1 Score:  {train_f1:.4f}")

        logger.info("\n" + "="*60)
        logger.info("TEST RESULTS")
        logger.info("="*60)
        logger.info(f"Test Accuracy:  {test_accuracy:.4f}")
        logger.info(f"Test Precision: {test_precision:.4f}")
        logger.info(f"Test Recall:    {test_recall:.4f}")
        logger.info(f"Test F1 Score:  {test_f1:.4f}")

        # 7. Confusion Matrix
        logger.info("\n" + "="*60)
        logger.info("CONFUSION MATRIX (Test Set)")
        logger.info("="*60)
        cm = confusion_matrix(y_test, y_test_pred)
        classes = sorted(y_test.unique())
        logger.info(f"Classes: {classes}")
        logger.info(f"\n{cm}")

        # 8. Classification Report
        logger.info("\n" + "="*60)
        logger.info("CLASSIFICATION REPORT (Test Set)")
        logger.info("="*60)
        report = classification_report(y_test, y_test_pred)
        logger.info(f"\n{report}")

        # Save classification report as artifact
        report_path = model_output_dir / "classification_report.txt"
        with open(report_path, 'w') as f:
            f.write(f"Model: {model_type}\n")
            f.write(f"Run ID: {run.info.run_id}\n\n")
            f.write("Test Set Classification Report:\n")
            f.write("="*60 + "\n")
            f.write(report)
            f.write("\n\nConfusion Matrix:\n")
            f.write("="*60 + "\n")
            f.write(f"Classes: {classes}\n")
            f.write(f"{cm}\n")
        mlflow.log_artifact(report_path)
        logger.info(f"Classification report saved to: {report_path}")

        # 9. Save model
        model_path = model_output_dir / f"{model_type}_model.joblib"
        joblib.dump(model, model_path)
        logger.success(f"Model saved to: {model_path}")

        # Log model to MLflow
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name=f"iris_{model_type}"
        )
        logger.success("Model logged to MLflow")

        # 10. Log tags
        mlflow.set_tag("stage", "baseline")
        mlflow.set_tag("model_family", "linear")
        mlflow.set_tag("dataset", "iris")

        logger.info("\n" + "="*60)
        logger.info("MLFLOW TRACKING")
        logger.info("="*60)
        logger.info(f"Experiment: {experiment_name}")
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"Run Name: {run_name}")
        logger.info(f"Artifact URI: {run.info.artifact_uri}")
        logger.success("Training pipeline complete!")


if __name__ == "__main__":
    app()
