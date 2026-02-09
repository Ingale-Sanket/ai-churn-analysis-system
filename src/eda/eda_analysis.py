import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(df: pd.DataFrame):

#performing exploratory data analysis on the raw churn dataset persent in the eda folder

    print("\nDataset Shape:\n", df.shape)
    print("\nColumns:\n", df.columns)
    print("\nData Types:\n", df.dtypes)

    print("\nMissing values:\n", df.isnull().sum())


    #this step will be tragetting the distribution of the target variable

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")

    plt.show()

    # now numerical featuren anaysis

    if "MonthlyCharges" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.histplot(df["MonthlyCharges"], kde=True)
        plt.title("Monthly Charges Distribution")
        plt.show()


        #correlation analysis on heatmap but only numeric columns

        numeric_df = df.select_dtypes(include=["int64", "float64"])

        if not numeric_df.empty:
            plt.figure(figsize=(10, 8))
            sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
            plt.title("Correlation Heatmap")
            plt.show()