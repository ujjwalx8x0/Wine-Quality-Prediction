
import os
import zipfile
import urllib.request
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

DATA_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
DATA_FILE = "winequality-red.csv"
MODEL_FILE = "wine_quality_model.pkl"

FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

def train_if_needed():

    if not os.path.exists(DATA_FILE):
        print("Downloading Wine Quality dataset...")

        urllib.request.urlretrieve(DATA_URL, "wine_data.zip")

        with zipfile.ZipFile("wine_data.zip", "r") as z:
            csv_file = next(
                name for name in z.namelist()
                if name.endswith("winequality-red.csv")
            )
            with z.open(csv_file) as f:
                df = pd.read_csv(f, sep=";")

        df.to_csv(DATA_FILE, index=False)

    else:
        df = pd.read_csv(DATA_FILE)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    X = df[FEATURES]
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    print("Training Random Forest model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

    joblib.dump(model, MODEL_FILE)

    print("Model trained successfully!")
    print("Model saved as:", MODEL_FILE)


if __name__ == "__main__":
    train_if_needed()
