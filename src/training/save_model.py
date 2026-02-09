import joblib
from pathlib import Path


def save_model(model, path="models/churn_model.pkl"):
    """
    Save trained model to disk.
    """

    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, path)

    print(f"\nModel saved at: {path}")
