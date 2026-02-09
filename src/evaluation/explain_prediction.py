import numpy as np


def explain_prediction(model, X, feature_columns, top_n=3):
    """
    Explain prediction using model coefficients.
    """

    coefficients = model.coef_[0]

    # contribution = feature value * coefficient
    contributions = X.iloc[0].values * coefficients

    # get top contributing features
    top_indices = np.argsort(np.abs(contributions))[-top_n:]

    explanations = []

    for idx in reversed(top_indices):
        feature = feature_columns[idx]
        value = contributions[idx]

        if value > 0:
            explanations.append(f"{feature} increases churn risk")
        else:
            explanations.append(f"{feature} reduces churn risk")

    return explanations
