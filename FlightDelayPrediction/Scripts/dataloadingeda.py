import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    """
    Load the flight delay dataset and perform basic exploratory data analysis (EDA).

    Steps:
    - Load CSV from the Data folder
    - Display first few rows
    - Check for missing values
    - Create example plots (histograms and box plots)
      and save them into the Outputs folder
    """

    # Resolve project root as the parent of this Scripts directory
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(scripts_dir)

    data_dir = os.path.join(project_root, "Data")
    outputs_dir = os.path.join(project_root, "Outputs")

    os.makedirs(outputs_dir, exist_ok=True)

    # Change this filename if your CSV has a different name
    csv_filename = "qatar_airways_cbi_dataset_small.csv"
    csv_path = os.path.join(data_dir, csv_filename)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV file not found at {csv_path}. "
            f"Please place your dataset in the Data folder with the name '{csv_filename}'."
        )

    # ------------------------------
    # Load data
    # ------------------------------
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # ------------------------------
    # Basic EDA
    # ------------------------------
    print("\n=== First 5 rows ===")
    print(df.head())

    print("\n=== DataFrame info ===")
    df.info()

    print("\n=== Missing values per column ===")
    print(df.isnull().sum())

    print("\n=== Summary statistics (numeric columns) ===")
    print(df.describe())

    # ------------------------------
    # Plots
    # ------------------------------
    sns.set(style="whitegrid")

    # Histograms for numeric columns
    numeric_cols = df.select_dtypes(include="number").columns

    if len(numeric_cols) > 0:
        plt.figure(figsize=(12, 8))
        df[numeric_cols].hist(bins=30, figsize=(12, 8))
        plt.tight_layout()
        hist_path = os.path.join(outputs_dir, "numeric_histograms.png")
        plt.savefig(hist_path)
        plt.close("all")
        print(f"\nSaved numeric histograms to: {hist_path}")

        # Box plot for the first numeric column as an example
        first_num_col = numeric_cols[0]
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=df[first_num_col])
        plt.title(f"Box plot of {first_num_col}")
        boxplot_path = os.path.join(outputs_dir, f"boxplot_{first_num_col}.png")
        plt.savefig(boxplot_path)
        plt.close()
        print(f"Saved box plot to: {boxplot_path}")
    else:
        print("\nNo numeric columns found for histogram/box plot.")


if __name__ == "__main__":
    main()

