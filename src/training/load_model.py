import joblib


feature_columns = joblib.load("models/feature_columns.pkl")



def load_model(path="models/churn_model.pkl"):
    """
    Load trained model from disk.
    """
    model = joblib.load(path)
    return model
