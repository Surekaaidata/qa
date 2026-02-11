
import os

import joblib
import pandas as pd


def get_first_existing_column(df: pd.DataFrame, candidates):
    """Return the first column name from candidates that exists in df, else None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def main():
    """
    Load the trained model and engineered dataset, make predictions,
    and save them to a new CSV file.

    - Model: Outputs/linear_regression_model.joblib
    - Data : Outputs/flight_delay_features.csv
    - Output CSV: Outputs/QatarAirways.csv
    """

    # Resolve project root and Outputs folder
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(scripts_dir)
    outputs_dir = os.path.join(project_root, "Outputs")

    model_path = os.path.join(outputs_dir, "linear_regression_model.joblib")
    data_path = os.path.join(outputs_dir, "flight_delay_features.csv")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please run 'model_training.py' first."
        )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Engineered data file not found at {data_path}. "
            "Please run 'feature_engineering.py' first."
        )

    # Load model and data
    model = joblib.load(model_path)
    print("Model loaded successfully.")

    df = pd.read_csv(data_path)
    print(f"Loaded data for prediction with shape: {df.shape}")

    # Identify target column in case it is present (we don't use it as a feature)
    delay_candidates = [
        "on_time_performance_pct",  # used as target during training
        "Delay",
        "ArrDelay",
        "ArrivalDelay",
        "DelayMinutes",
        "delay_minutes",
    ]
    target_col = get_first_existing_column(df, delay_candidates)

    features_df = df.drop(columns=[target_col]) if target_col else df

    # Use only numeric feature columns
    X = features_df.select_dtypes(include="number")

    # Align columns to what the model was trained on, if available
    if hasattr(model, "feature_names_in_"):
        feature_names = list(model.feature_names_in_)
        X = X[feature_names]

    print(f"Using feature matrix of shape: {X.shape}")

    # Make predictions
    predictions = model.predict(X)

    # Save predictions alongside original data
    output_df = df.copy()
    pred_col_name = (
        f"predicted_{target_col}" if target_col else "prediction"
    )
    output_df[pred_col_name] = predictions

    output_path = os.path.join(outputs_dir, "QatarAirways.csv")
    output_df.to_csv(output_path, index=False)

    print(f"Predictions saved to: {output_path}")


if __name__ == "__main__":
    main()
