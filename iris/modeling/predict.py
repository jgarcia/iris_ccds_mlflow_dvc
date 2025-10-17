from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from iris.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()
console = Console()


def load_model_and_scaler(
    model_path: Path,
    scaler_path: Path = PROCESSED_DATA_DIR / "scaler.joblib"
):
    """
    Load trained model and scaler from disk.

    Args:
        model_path: Path to trained model file
        scaler_path: Path to saved StandardScaler

    Returns:
        Tuple of (model, scaler)
    """
    logger.info(f"Loading model from: {model_path}")
    model = joblib.load(model_path)

    logger.info(f"Loading scaler from: {scaler_path}")
    scaler = joblib.load(scaler_path)

    return model, scaler


def validate_features(df: pd.DataFrame) -> bool:
    """
    Validate that input DataFrame has required features.

    Args:
        df: Input DataFrame to validate

    Returns:
        True if valid, raises ValueError otherwise
    """
    required_features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

    # Check if all required features are present
    missing_features = set(required_features) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    # Check for missing values
    if df[required_features].isnull().any().any():
        raise ValueError("Input data contains missing values")

    # Check data types
    for feature in required_features:
        if not pd.api.types.is_numeric_dtype(df[feature]):
            raise ValueError(f"Feature '{feature}' must be numeric")

    return True


def preprocess_features(df: pd.DataFrame, scaler) -> pd.DataFrame:
    """
    Preprocess features using the saved scaler.

    Args:
        df: Input DataFrame with raw features
        scaler: Fitted StandardScaler

    Returns:
        DataFrame with scaled features
    """
    feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

    # Extract features in correct order
    X = df[feature_columns].copy()

    # Apply scaling
    X_scaled = scaler.transform(X)

    # Return as DataFrame with original column names
    return pd.DataFrame(X_scaled, columns=feature_columns, index=df.index)


def display_predictions(
    df: pd.DataFrame,
    predictions: list,
    probabilities: Optional[list] = None
):
    """
    Display predictions in a formatted table.

    Args:
        df: Original input DataFrame
        predictions: Model predictions
        probabilities: Prediction probabilities (optional)
    """
    table = Table(title="Prediction Results", show_header=True, header_style="bold magenta")

    # Add columns
    table.add_column("Sample", style="dim")
    table.add_column("Sepal Length", justify="right")
    table.add_column("Sepal Width", justify="right")
    table.add_column("Petal Length", justify="right")
    table.add_column("Petal Width", justify="right")
    table.add_column("Predicted Species", style="bold green")

    if probabilities is not None:
        table.add_column("Confidence", justify="right")

    # Add rows
    for idx, (_, row) in enumerate(df.iterrows()):
        row_data = [
            str(idx + 1),
            f"{row['sepal_length']:.2f}",
            f"{row['sepal_width']:.2f}",
            f"{row['petal_length']:.2f}",
            f"{row['petal_width']:.2f}",
            predictions[idx]
        ]

        if probabilities is not None:
            max_prob = probabilities[idx].max()
            row_data.append(f"{max_prob:.2%}")

        table.add_row(*row_data)

    console.print(table)


@app.command()
def predict_csv(
    input_path: Path = typer.Argument(..., help="Path to input CSV file with features"),
    output_path: Optional[Path] = typer.Option(None, help="Path to save predictions CSV (optional)"),
    model_path: Path = typer.Option(
        MODELS_DIR / "svm_model.joblib",
        help="Path to trained model"
    ),
    scaler_path: Path = typer.Option(
        PROCESSED_DATA_DIR / "scaler.joblib",
        help="Path to fitted scaler"
    ),
    show_probabilities: bool = typer.Option(
        True,
        "--probabilities/--no-probabilities",
        help="Show prediction probabilities"
    )
):
    """
    Make predictions on a CSV file containing iris measurements.

    The CSV should have columns: sepal_length, sepal_width, petal_length, petal_width

    Example:
        poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv
        poetry run python -m iris.modeling.predict predict-csv data/test_samples.csv --output-path predictions.csv
    """
    logger.info(f"Starting prediction pipeline for: {input_path}")

    # 1. Load input data
    logger.info(f"Loading input data from: {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} samples")

    # 2. Validate features
    logger.info("Validating input features...")
    try:
        validate_features(df)
        logger.success("Input validation passed!")
    except ValueError as e:
        logger.error(f"Validation failed: {e}")
        raise typer.Exit(code=1)

    # 3. Load model and scaler
    model, scaler = load_model_and_scaler(model_path, scaler_path)
    logger.success("Model and scaler loaded successfully!")

    # 4. Preprocess features
    logger.info("Preprocessing features...")
    X_scaled = preprocess_features(df, scaler)

    # 5. Make predictions
    logger.info("Making predictions...")
    predictions = model.predict(X_scaled)

    # Get probabilities if model supports it
    probabilities = None
    if show_probabilities and hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_scaled)

    # 6. Display results
    display_predictions(df, predictions, probabilities)

    # 7. Save to file if requested
    if output_path:
        output_df = df.copy()
        output_df['predicted_species'] = predictions

        if probabilities is not None:
            # Add confidence scores
            output_df['confidence'] = probabilities.max(axis=1)

            # Add probabilities for each class
            classes = model.classes_
            for idx, cls in enumerate(classes):
                output_df[f'prob_{cls}'] = probabilities[:, idx]

        output_df.to_csv(output_path, index=False)
        logger.success(f"Predictions saved to: {output_path}")

    logger.success("Prediction pipeline complete!")


@app.command()
def predict_single(
    sepal_length: float = typer.Argument(..., help="Sepal length in cm"),
    sepal_width: float = typer.Argument(..., help="Sepal width in cm"),
    petal_length: float = typer.Argument(..., help="Petal length in cm"),
    petal_width: float = typer.Argument(..., help="Petal width in cm"),
    model_path: Path = typer.Option(
        MODELS_DIR / "svm_model.joblib",
        help="Path to trained model"
    ),
    scaler_path: Path = typer.Option(
        PROCESSED_DATA_DIR / "scaler.joblib",
        help="Path to fitted scaler"
    ),
):
    """
    Make a prediction for a single iris flower.

    Example:
        poetry run python -m iris.modeling.predict predict-single 5.1 3.5 1.4 0.2
        poetry run python -m iris.modeling.predict predict-single 6.3 2.9 5.6 1.8
    """
    logger.info("Starting single sample prediction...")

    # 1. Create DataFrame from input
    df = pd.DataFrame({
        'sepal_length': [sepal_length],
        'sepal_width': [sepal_width],
        'petal_length': [petal_length],
        'petal_width': [petal_width]
    })

    # 2. Validate features
    try:
        validate_features(df)
    except ValueError as e:
        logger.error(f"Validation failed: {e}")
        raise typer.Exit(code=1)

    # 3. Load model and scaler
    model, scaler = load_model_and_scaler(model_path, scaler_path)

    # 4. Preprocess and predict
    X_scaled = preprocess_features(df, scaler)
    prediction = model.predict(X_scaled)[0]

    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_scaled)[0]
        classes = model.classes_

        # Display results with probabilities
        console.print("\n[bold green]Prediction Result:[/bold green]")
        console.print(f"  Species: [bold cyan]{prediction}[/bold cyan]")
        console.print("\n[bold]Class Probabilities:[/bold]")

        prob_table = Table(show_header=True, header_style="bold magenta")
        prob_table.add_column("Class", style="cyan")
        prob_table.add_column("Probability", justify="right")

        for cls, prob in zip(classes, probabilities):
            prob_table.add_row(cls, f"{prob:.4f} ({prob*100:.2f}%)")

        console.print(prob_table)
    else:
        console.print(f"\n[bold green]Predicted Species:[/bold green] [bold cyan]{prediction}[/bold cyan]")

    logger.success("Prediction complete!")


@app.command()
def list_models():
    """
    List all available trained models in the models directory.
    """
    console.print("\n[bold]Available Models:[/bold]\n")

    models_table = Table(show_header=True, header_style="bold magenta")
    models_table.add_column("Model File", style="cyan")
    models_table.add_column("Size", justify="right")
    models_table.add_column("Modified", justify="right")

    model_files = sorted(MODELS_DIR.glob("*.joblib"))

    if not model_files:
        console.print("[yellow]No models found in models directory[/yellow]")
        return

    for model_file in model_files:
        size_mb = model_file.stat().st_size / 1024 / 1024
        modified = pd.Timestamp(model_file.stat().st_mtime, unit='s').strftime('%Y-%m-%d %H:%M')
        models_table.add_row(
            model_file.name,
            f"{size_mb:.2f} MB",
            modified
        )

    console.print(models_table)
    console.print(f"\nModels directory: [dim]{MODELS_DIR}[/dim]\n")


if __name__ == "__main__":
    app()
