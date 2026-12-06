# Wine Bloom 🍷
A cute wine-themed machine-learning web app that predicts a red wine's quality score from its physicochemical properties.

## Features
- Flask web frontend with a burgundy, blush-pink and cream theme
- Random Forest regression model
- Predicts an estimated quality score from 0 to 10
- Downloads the UCI red wine quality dataset automatically on first run
- Prints MAE and R² evaluation metrics during training

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Open Terminal in VS Code and run:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   python train_model.py
   python app.py
   ```

4. Open the local address shown in the terminal (usually http://127.0.0.1:5000).

The first training run needs an internet connection to download `winequality-red.csv`. The dataset is then saved in this folder, so later runs can use the local copy.

## Inputs
All 11 model features are required. Use values from a wine lab report or the dataset. The prediction is an estimate, not a professional wine-tasting result.

## Dataset
UCI Machine Learning Repository — Wine Quality dataset (red wine subset).
