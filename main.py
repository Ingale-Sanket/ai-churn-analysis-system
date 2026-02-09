from src.ingestion.load_data import load_raw_data
from src.validation.validate_data import validate_data
from src.eda.eda_analysis import run_eda
from src.features.build_features import build_features
from src.training.train_model import train_model
from src.evaluation.evaluate_model import evaluate_model
from src.training.save_model import save_model




if __name__ == "__main__":

    df = load_raw_data("data/raw/customer_churn.csv")

    validate_data(df)

    run_eda(df)

    X, y = build_features(df)

    model, X_test, y_test = train_model(X, y)

    evaluate_model(model, X_test, y_test)

    save_model(model, X.columns)



