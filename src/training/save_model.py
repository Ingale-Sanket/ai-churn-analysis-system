import joblib
from pathlib import Path


def save_model(model, feature_columns):
    """
    Save trained model and feature columns.
    """

    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, "models/churn_model.pkl")
    joblib.dump(feature_columns, "models/feature_columns.pkl")

    print("\nModel and feature columns saved successfully.")
