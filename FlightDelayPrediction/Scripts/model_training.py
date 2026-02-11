import os
import math

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib


def get_first_existing_column(df: pd.DataFrame, candidates):
    """Return the first column name from candidates that exists in df, else None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def main():
    """
    Train and evaluate a simple regression model for flight delay prediction.

    Steps:
    - Load feature-engineered dataset from the Outputs folder
    - Choose a target delay column
    - Split data into train and test sets
    - Train Linear Regression model
    - Evaluate using MAE and RMSE
    - Save model and metrics to the Outputs folder
    """

    # Resolve project paths
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(scripts_dir)
    outputs_dir = os.path.join(project_root, "Outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    # This should match the output from feature_engineering.py
    features_path = os.path.join(outputs_dir, "flight_delay_features.csv")

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"Feature file not found at {features_path}. "
            "Please run 'feature_engineering.py' first to generate it."
        )

    print(f"Loading engineered features from: {features_path}")
    df = pd.read_csv(features_path)

    print("\n=== Data shape ===")
    print(df.shape)

    # --------------------------------
    # Select target column (delay)
    # --------------------------------
    # Try common delay/ performance column names; adjust as needed for your dataset
    delay_candidates = [
        "on_time_performance_pct",  # present in current dataset, used as target here
        "Delay",
        "ArrDelay",
        "ArrivalDelay",
        "DelayMinutes",
        "delay_minutes",
    ]
    target_col = get_first_existing_column(df, delay_candidates)

    if target_col is None:
        raise ValueError(
            "No delay target column found. "
            f"Tried: {delay_candidates}. "
            "Please update 'delay_candidates' to match your dataset."
        )

    print(f"\nUsing '{target_col}' as target (delay) column.")

    # Use only numeric columns as features to avoid issues with non-numeric data
    feature_df = df.drop(columns=[target_col])
    X = feature_df.select_dtypes(include="number")
    y = df[target_col]

    # --------------------------------
    # Train / test split
    # --------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n=== Train/test shapes ===")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    # --------------------------------
    # Train model
    # --------------------------------
    model = LinearRegression()
    model.fit(X_train, y_train)

    # --------------------------------
    # Evaluate model
    # --------------------------------
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = math.sqrt(mse)

    print("\n=== Evaluation metrics ===")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # --------------------------------
    # Save model and metrics
    # --------------------------------
    model_path = os.path.join(outputs_dir, "linear_regression_model.joblib")
    metrics_path = os.path.join(outputs_dir, "model_metrics.txt")

    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Linear Regression model performance\n")
        f.write(f"Target column: {target_col}\n")
        f.write(f"MAE : {mae:.4f}\n")
        f.write(f"RMSE: {rmse:.4f}\n")

    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()

