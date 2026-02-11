
import os

import pandas as pd


def get_first_existing_column(df: pd.DataFrame, candidates):
    """Return the first column name from candidates that exists in df, else None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def main():
    """
    Perform basic feature engineering for the flight delay dataset.

    Steps:
    - Load raw CSV from the Data folder
    - Handle missing values
    - Encode categorical variables (e.g. Airline, airport codes)
    - Create new features from departure time (hour, day of week)
    - Scale numerical features (simple min-max scaling)
    - Save engineered dataset to the Outputs folder
    """

    # Resolve project paths
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(scripts_dir)

    data_dir = os.path.join(project_root, "Data")
    outputs_dir = os.path.join(project_root, "Outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    # Adjust the filename here if your data file has a different name
    csv_filename = "qatar_airways_cbi_dataset_small.csv"
    csv_path = os.path.join(data_dir, csv_filename)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV file not found at {csv_path}. "
            f"Please place your dataset in the Data folder with the name '{csv_filename}'."
        )

    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    print("\n=== Original shape ===")
    print(df.shape)

    # ------------------------------
    # Handle missing values
    # ------------------------------
    print("\n=== Missing values before handling ===")
    print(df.isnull().sum())

    # Fill numeric columns with median
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)

    # Fill categorical columns with mode (most frequent)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            mode_value = df[col].mode(dropna=True)
            if not mode_value.empty:
                df[col] = df[col].fillna(mode_value.iloc[0])
            else:
                # If no mode (all NaN), just fill with a placeholder
                df[col] = df[col].fillna("Unknown")

    print("\n=== Missing values after handling ===")
    print(df.isnull().sum())

    # ------------------------------
    # Create new features from departure time
    # ------------------------------
    # Try to find a departure time column by common names
    dep_time_col = get_first_existing_column(
        df,
        ["DepartureTime", "DepTime", "ScheduledDepartureTime", "CRSDepTime"],
    )

    if dep_time_col:
        print(f"\nUsing '{dep_time_col}' as departure time column for feature creation.")

        # Try to infer datetime; errors='coerce' will turn unparseable values into NaT
        dep_time = pd.to_datetime(df[dep_time_col], errors="coerce")

        df["dep_hour"] = dep_time.dt.hour
        df["dep_dayofweek"] = dep_time.dt.dayofweek  # Monday=0, Sunday=6
    else:
        print(
            "\nNo departure time column found among expected names; "
            "skipping dep_hour and dep_dayofweek feature creation."
        )

    # ------------------------------
    # Encode categorical variables (one-hot encoding)
    # ------------------------------
    # Specific example columns; will only encode if they exist
    example_cat_cols = [
        "Airline",
        "Carrier",
        "Origin",
        "OriginAirport",
        "Destination",
        "DestinationAirport",
    ]
    cols_to_encode = [c for c in example_cat_cols if c in df.columns]

    if cols_to_encode:
        print(f"\nEncoding categorical columns: {cols_to_encode}")
        df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
    else:
        print("\nNo expected categorical columns found to encode.")

    # ------------------------------
    # Scale numerical features (min-max scaling as an example)
    # ------------------------------
    scale_cols = df.select_dtypes(include="number").columns

    if len(scale_cols) > 0:
        print(f"\nScaling numerical columns (min-max): {list(scale_cols)[:10]} ...")
        df_scaled = df.copy()
        for col in scale_cols:
            col_min = df_scaled[col].min()
            col_max = df_scaled[col].max()
            if col_max > col_min:
                df_scaled[col] = (df_scaled[col] - col_min) / (col_max - col_min)
            else:
                # Avoid division by zero when all values are the same
                df_scaled[col] = 0.0
    else:
        print("\nNo numerical columns found to scale.")
        df_scaled = df

    # ------------------------------
    # Save engineered dataset
    # ------------------------------
    output_path = os.path.join(outputs_dir, "flight_delay_features.csv")
    df_scaled.to_csv(output_path, index=False)
    print(f"\nFeature-engineered dataset saved to: {output_path}")


if __name__ == "__main__":
    main()

