from pathlib import Path

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import typer

from iris.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    # ---- PATHS ----
    input_path: Path = RAW_DATA_DIR / "iris.csv",
    output_dir: Path = PROCESSED_DATA_DIR,
    # ---- PREPROCESSING PARAMETERS ----
    test_size: float = 0.2,
    random_state: int = 42,
    remove_duplicates: bool = True,
    scale_features: bool = True,
):
    """
    Preprocess the Iris dataset for machine learning.

    Steps:
    1. Load raw data
    2. Remove duplicate rows (optional)
    3. Split into train/test sets (stratified)
    4. Scale features using StandardScaler (optional)
    5. Save processed datasets

    Args:
        input_path: Path to raw iris.csv file
        output_dir: Directory to save processed data
        test_size: Proportion of data for test set (default: 0.2)
        random_state: Random seed for reproducibility (default: 42)
        remove_duplicates: Whether to remove duplicate rows (default: True)
        scale_features: Whether to apply StandardScaler (default: True)
    """
    logger.info("Starting data preprocessing pipeline...")

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw data
    logger.info(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    # 2. Remove duplicates if requested
    if remove_duplicates:
        original_size = len(df)
        df = df.drop_duplicates()
        duplicates_removed = original_size - len(df)
        if duplicates_removed > 0:
            logger.warning(f"Removed {duplicates_removed} duplicate rows")
            logger.info(f"Dataset size after deduplication: {len(df)} rows")
        else:
            logger.info("No duplicate rows found")

    # 3. Separate features and target
    feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    target_column = 'species'

    X = df[feature_columns]
    y = df[target_column]

    logger.info(f"Features: {feature_columns}")
    logger.info(f"Target: {target_column}")
    logger.info(f"Class distribution:\n{y.value_counts()}")

    # 4. Split into train/test sets (stratified to maintain class balance)
    logger.info(f"Splitting data: {(1-test_size)*100:.0f}% train, {test_size*100:.0f}% test")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Maintain class balance in splits
    )

    logger.info(f"Train set size: {len(X_train)} samples")
    logger.info(f"Test set size: {len(X_test)} samples")
    logger.info(f"Train class distribution:\n{y_train.value_counts()}")
    logger.info(f"Test class distribution:\n{y_test.value_counts()}")

    # 5. Scale features if requested
    if scale_features:
        logger.info("Applying StandardScaler to features...")
        scaler = StandardScaler()

        # Fit on training data only to prevent data leakage
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=feature_columns,
            index=X_train.index
        )

        # Transform test data using training statistics
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=feature_columns,
            index=X_test.index
        )

        logger.info("Feature scaling complete")
        logger.info(f"Scaler mean: {scaler.mean_}")
        logger.info(f"Scaler std: {scaler.scale_}")

        # Use scaled features
        X_train = X_train_scaled
        X_test = X_test_scaled

        # Save scaler for later use in predictions
        import joblib
        scaler_path = output_dir / "scaler.joblib"
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to: {scaler_path}")

    # 6. Combine features and target for saving
    train_df = X_train.copy()
    train_df[target_column] = y_train

    test_df = X_test.copy()
    test_df[target_column] = y_test

    # 7. Save processed datasets
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.success(f"Training data saved to: {train_path}")
    logger.success(f"Test data saved to: {test_path}")

    # Summary statistics
    logger.info("\n" + "="*50)
    logger.info("PREPROCESSING SUMMARY")
    logger.info("="*50)
    logger.info(f"Input: {input_path}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Duplicates removed: {remove_duplicates}")
    logger.info(f"Features scaled: {scale_features}")
    logger.info(f"Train/test split: {(1-test_size)*100:.0f}/{test_size*100:.0f}")
    logger.info(f"Random state: {random_state}")
    logger.info(f"Final train size: {len(train_df)}")
    logger.info(f"Final test size: {len(test_df)}")
    logger.success("Preprocessing pipeline complete!")


if __name__ == "__main__":
    app()
