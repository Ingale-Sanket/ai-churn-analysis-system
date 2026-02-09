import pandas as pd
from pathlib import Path


def load_raw_data(file_path: str):
    """
    Load raw dataset from CSV file.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found")

    df = pd.read_csv(file_path)
    return df
