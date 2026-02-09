import pandas as pd


def build_features(df: pd.DataFrame):
    """
    Prepare dataset for ML training.
    """

    df = df.copy()

    # -------------------------
    # Fix TotalCharges column
    # -------------------------
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # fill missing values created during conversion
    df["TotalCharges"].fillna(
        df["TotalCharges"].median(),
        inplace=True
    )

    # -------------------------
    # Drop unnecessary column
    # -------------------------
    df.drop("customerID", axis=1, inplace=True)

    # -------------------------
    # Convert target variable
    # -------------------------
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # -------------------------
    # One-hot encode categorical columns
    # -------------------------
    df = pd.get_dummies(df, drop_first=True)

    # -------------------------
    # Split features and target
    # -------------------------
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    return X, y
