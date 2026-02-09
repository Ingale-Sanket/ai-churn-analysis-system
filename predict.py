import pandas as pd
import joblib
from src.training.load_model import load_model
from src.features.build_features import build_features
from src.features.build_features import build_features
from src.evaluation.explain_prediction import explain_prediction






def predict_churn():
    print("Prediction script started")

    model = load_model()
    feature_columns = joblib.load("models/feature_columns.pkl")


    sample_customer = {
        "customerID": ["0001"],
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["Fiber optic"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["Yes"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [89.5],
        "TotalCharges": ["1080.5"],
        "Churn": ["No"]
    }

    df = pd.DataFrame(sample_customer)

    X, _ = build_features(df)

# Align prediction features with training features
    X = X.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]

    if prediction == 1:
        print(f"Customer likely to churn (probability={probability:.2f})")
    else:
        print(f"Customer likely to stay (probability={probability:.2f})")


        def predict_churn():
            print("Prediction script started")

    model = load_model()
    feature_columns = joblib.load("models/feature_columns.pkl")

    df = pd.DataFrame(sample_customer)

    X, _ = build_features(df)

    X = X.reindex(columns=feature_columns, fill_value=0)

    # ---------- PREDICTION ----------
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]

  

    # ---------- EXPLANATION (PUT HERE) ----------
    explanations = explain_prediction(
        model,
        X,
        feature_columns
    )

    print("\nTop reasons:")
    for reason in explanations:
        print("-", reason)



if __name__ == "__main__":
    predict_churn()
