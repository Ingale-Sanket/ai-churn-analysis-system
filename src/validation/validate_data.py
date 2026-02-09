import pandas as pd


def validate_data(df: pd.DataFrame):
    if df.empty:
        raise ValueError("Dataset is empty")

    if df.isnull().sum().any():
        print("Warning: Dataset contains missing values")

    if df.duplicated().any():
        print("Warning: Dataset contains duplicate rows")

    print("Data validation completed successfully.")
