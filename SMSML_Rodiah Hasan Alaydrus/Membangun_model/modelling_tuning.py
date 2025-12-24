import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import os
import warnings

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Default")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(42)

    # Membuat dataset preprocessed
    file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "insurance_preprocessed.csv"
    )
    data = pd.read_csv(file_path)

    X = data.drop("charges", axis=1)
    y = data["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Calon hyperparameter
    n_estimators_list = [50, 100]
    max_depth_list = [None, 10]

    for n_estimators in n_estimators_list:
        for max_depth in max_depth_list:

            with mlflow.start_run():

                # Model dengan tuned hyperparameters
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=42
                )

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                # Metrics
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_test, y_pred)

                # Manual logging
                mlflow.log_param("n_estimators", n_estimators)
                mlflow.log_param("max_depth", max_depth)

                mlflow.log_metric("MAE", mae)
                mlflow.log_metric("MSE", mse)
                mlflow.log_metric("RMSE", rmse)
                mlflow.log_metric("R2", r2)

                # Log model
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="random_forest_model",
                    input_example=X_train.head(5)
                )
