from pathlib import Path
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    auc,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from iris.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


def ensure_figures_dir():
    """Ensure the figures directory exists."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_test_data():
    """Load test data and return features and labels."""
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    X_test = test_df[feature_columns]
    y_test = test_df['species']
    return X_test, y_test


def load_model_and_predict(model_path: Path, X_test):
    """Load model and make predictions."""
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    return model, y_pred, y_proba


@app.command()
def confusion_matrices(
    output_dir: Path = typer.Option(FIGURES_DIR, help="Output directory for plots")
):
    """
    Generate confusion matrix heatmaps for all trained models.

    Creates individual confusion matrices and a combined comparison plot.
    """
    logger.info("Generating confusion matrices...")
    ensure_figures_dir()

    # Load test data
    X_test, y_test = load_test_data()
    classes = sorted(y_test.unique())

    # Models to visualize
    models = {
        'Logistic Regression': MODELS_DIR / 'logistic_regression_model.joblib',
        'SVM (RBF)': MODELS_DIR / 'svm_model.joblib',
        'Random Forest': MODELS_DIR / 'random_forest_model.joblib'
    }

    # Create combined figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Confusion Matrices - Model Comparison', fontsize=14, fontweight='bold')

    for idx, (model_name, model_path) in enumerate(models.items()):
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            continue

        logger.info(f"Processing {model_name}...")

        # Load and predict
        model, y_pred, _ = load_model_and_predict(model_path, X_test)

        # Compute confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=classes)

        # Plot individual confusion matrix
        fig_single, ax_single = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(ax=ax_single, cmap='Blues', values_format='d')
        ax_single.set_title(f'Confusion Matrix - {model_name}', fontsize=12, fontweight='bold')
        plt.tight_layout()

        # Save individual plot
        output_path = output_dir / f'confusion_matrix_{model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")}.png'
        fig_single.savefig(output_path, bbox_inches='tight')
        plt.close(fig_single)
        logger.success(f"Saved: {output_path}")

        # Add to combined plot
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(ax=axes[idx], cmap='Blues', values_format='d')
        axes[idx].set_title(model_name, fontweight='bold')
        axes[idx].grid(False)

    # Save combined plot
    plt.tight_layout()
    combined_path = output_dir / 'confusion_matrices_comparison.png'
    fig.savefig(combined_path, bbox_inches='tight')
    plt.close(fig)
    logger.success(f"Saved combined plot: {combined_path}")


@app.command()
def roc_curves(
    output_dir: Path = typer.Option(FIGURES_DIR, help="Output directory for plots")
):
    """
    Generate ROC curves and compute AUC scores for all models.

    Creates both individual and combined ROC curve plots.
    """
    logger.info("Generating ROC curves...")
    ensure_figures_dir()

    # Load test data
    X_test, y_test = load_test_data()
    classes = sorted(y_test.unique())
    n_classes = len(classes)

    # Binarize labels for multi-class ROC
    y_test_bin = label_binarize(y_test, classes=classes)

    # Models to visualize
    models = {
        'Logistic Regression': MODELS_DIR / 'logistic_regression_model.joblib',
        'SVM (RBF)': MODELS_DIR / 'svm_model.joblib',
        'Random Forest': MODELS_DIR / 'random_forest_model.joblib'
    }

    # Colors for each class
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    # Create combined figure for all models
    fig_combined, axes_combined = plt.subplots(1, 3, figsize=(18, 5))
    fig_combined.suptitle('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')

    for model_idx, (model_name, model_path) in enumerate(models.items()):
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            continue

        logger.info(f"Processing {model_name}...")

        # Load and predict
        model, _, y_proba = load_model_and_predict(model_path, X_test)

        if y_proba is None:
            logger.warning(f"Model {model_name} does not support probability predictions")
            continue

        # Create individual figure
        fig_single, ax_single = plt.subplots(figsize=(8, 7))

        # Plot ROC curve for each class
        for i, (class_name, color) in enumerate(zip(classes, colors)):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)

            # Individual plot
            ax_single.plot(fpr, tpr, color=color, lw=2,
                          label=f'{class_name} (AUC = {roc_auc:.3f})')

            # Combined plot
            axes_combined[model_idx].plot(fpr, tpr, color=color, lw=2,
                                         label=f'{class_name} (AUC = {roc_auc:.3f})')

        # Individual plot formatting
        ax_single.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier (AUC = 0.500)')
        ax_single.set_xlim([0.0, 1.0])
        ax_single.set_ylim([0.0, 1.05])
        ax_single.set_xlabel('False Positive Rate', fontsize=11)
        ax_single.set_ylabel('True Positive Rate', fontsize=11)
        ax_single.set_title(f'ROC Curves - {model_name}', fontsize=12, fontweight='bold')
        ax_single.legend(loc='lower right', fontsize=9)
        ax_single.grid(True, alpha=0.3)

        # Save individual plot
        output_path = output_dir / f'roc_curve_{model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")}.png'
        fig_single.savefig(output_path, bbox_inches='tight')
        plt.close(fig_single)
        logger.success(f"Saved: {output_path}")

        # Combined plot formatting
        axes_combined[model_idx].plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5)
        axes_combined[model_idx].set_xlim([0.0, 1.0])
        axes_combined[model_idx].set_ylim([0.0, 1.05])
        axes_combined[model_idx].set_xlabel('False Positive Rate')
        axes_combined[model_idx].set_ylabel('True Positive Rate')
        axes_combined[model_idx].set_title(model_name, fontweight='bold')
        axes_combined[model_idx].legend(loc='lower right', fontsize=8)
        axes_combined[model_idx].grid(True, alpha=0.3)

    # Save combined plot
    plt.tight_layout()
    combined_path = output_dir / 'roc_curves_comparison.png'
    fig_combined.savefig(combined_path, bbox_inches='tight')
    plt.close(fig_combined)
    logger.success(f"Saved combined plot: {combined_path}")


@app.command()
def feature_importance(
    output_dir: Path = typer.Option(FIGURES_DIR, help="Output directory for plots")
):
    """
    Generate feature importance plot for Random Forest model.
    """
    logger.info("Generating feature importance plot...")
    ensure_figures_dir()

    model_path = MODELS_DIR / 'random_forest_model.joblib'

    if not model_path.exists():
        logger.error(f"Random Forest model not found: {model_path}")
        logger.info("Train the Random Forest model first using:")
        logger.info("  poetry run python -m iris.modeling.train --model-type random_forest --n-estimators 200")
        return

    # Load model
    model = joblib.load(model_path)

    if not hasattr(model, 'feature_importances_'):
        logger.error("Model does not have feature_importances_ attribute")
        return

    # Get feature importances
    feature_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_names)))
    bars = ax.barh(range(len(importances)), importances[indices], color=colors)

    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Feature Importance - Random Forest (200 trees)', fontsize=13, fontweight='bold')
    ax.invert_yaxis()

    # Add value labels on bars
    for i, (bar, imp) in enumerate(zip(bars, importances[indices])):
        ax.text(imp + 0.01, bar.get_y() + bar.get_height()/2,
                f'{imp:.4f}', va='center', fontsize=10)

    plt.tight_layout()
    output_path = output_dir / 'feature_importance_random_forest.png'
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.success(f"Saved: {output_path}")


@app.command()
def model_comparison(
    output_dir: Path = typer.Option(FIGURES_DIR, help="Output directory for plots")
):
    """
    Generate model performance comparison charts.

    Creates bar charts comparing accuracy, precision, recall, and F1 scores.
    """
    logger.info("Generating model comparison charts...")
    ensure_figures_dir()

    # Load test data
    X_test, y_test = load_test_data()

    # Models to compare
    models = {
        'Logistic\nRegression': MODELS_DIR / 'logistic_regression_model.joblib',
        'SVM\n(RBF)': MODELS_DIR / 'svm_model.joblib',
        'Random\nForest': MODELS_DIR / 'random_forest_model.joblib'
    }

    # Metrics storage
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    results = {
        'Model': [],
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'F1 Score': []
    }

    for model_name, model_path in models.items():
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            continue

        logger.info(f"Evaluating {model_name}...")

        # Load and predict
        model, y_pred, _ = load_model_and_predict(model_path, X_test)

        # Calculate metrics
        results['Model'].append(model_name)
        results['Accuracy'].append(accuracy_score(y_test, y_pred))
        results['Precision'].append(precision_score(y_test, y_pred, average='macro'))
        results['Recall'].append(recall_score(y_test, y_pred, average='macro'))
        results['F1 Score'].append(f1_score(y_test, y_pred, average='macro'))

    # Create DataFrame
    df = pd.DataFrame(results)

    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(df['Model']))
    width = 0.2

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = width * (i - 1.5)
        bars = ax.bar(x + offset, df[metric], width, label=metric, color=color, alpha=0.8)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison - All Metrics', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df['Model'])
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim([0.85, 1.02])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_path = output_dir / 'model_comparison_metrics.png'
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.success(f"Saved: {output_path}")

    # Create accuracy-only comparison (simpler visualization)
    fig, ax = plt.subplots(figsize=(10, 6))

    colors_simple = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(df['Model'], df['Accuracy'], color=colors_simple, alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Comparison', fontsize=13, fontweight='bold')
    ax.set_ylim([0.9, 1.0])
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels and improvement indicators
    baseline = df['Accuracy'].iloc[0]
    for i, (bar, acc) in enumerate(zip(bars, df['Accuracy'])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
               f'{height:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')

        if i > 0:
            improvement = acc - baseline
            if improvement > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height - 0.01,
                       f'+{improvement:.2%}', ha='center', va='top',
                       fontsize=9, color='green', fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / 'model_comparison_accuracy.png'
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.success(f"Saved: {output_path}")


@app.command()
def generate_all(
    output_dir: Path = typer.Option(FIGURES_DIR, help="Output directory for plots")
):
    """
    Generate all visualizations at once.

    Creates confusion matrices, ROC curves, feature importance, and comparison charts.
    """
    logger.info("=" * 60)
    logger.info("GENERATING ALL VISUALIZATIONS")
    logger.info("=" * 60)

    ensure_figures_dir()

    # Generate all plots
    logger.info("\n[1/4] Confusion Matrices")
    confusion_matrices(output_dir)

    logger.info("\n[2/4] ROC Curves")
    roc_curves(output_dir)

    logger.info("\n[3/4] Feature Importance")
    feature_importance(output_dir)

    logger.info("\n[4/4] Model Comparison")
    model_comparison(output_dir)

    logger.info("\n" + "=" * 60)
    logger.success("ALL VISUALIZATIONS COMPLETE!")
    logger.info("=" * 60)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Total plots generated: {len(list(output_dir.glob('*.png')))}")


if __name__ == "__main__":
    app()
