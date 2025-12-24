import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import os
import warnings


mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment("Default")
mlflow.autolog()

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Memuat dataset preprocessing
    file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "insurance_preprocessed.csv"
    )
    data = pd.read_csv(file_path)

    # Split data
    X = data.drop("charges", axis=1)
    y = data["charges"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    input_example = X_train.head(5)

    # Model regression
    model = RandomForestRegressor(n_estimators=100, random_state=42)

    # MLflow run (autolog sudah aktif, jadi log_param/log_metric otomatis)
    with mlflow.start_run():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # Mencatat metrik secara manual jika ingin melakukan kustomisasi
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Log model dengan contoh input
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example
        )
