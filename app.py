from flask import Flask, render_template, request
import joblib
import numpy as np
import os
from train_model import train_if_needed

app = Flask(__name__)
MODEL_PATH = "wine_quality_model.pkl"

def get_model():
    if not os.path.exists(MODEL_PATH):
        train_if_needed()
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            fields = [
                "fixed_acidity", "volatile_acidity", "citric_acid",
                "residual_sugar", "chlorides", "free_sulfur_dioxide",
                "total_sulfur_dioxide", "density", "ph", "sulphates",
                "alcohol"
            ]
            values = [float(request.form[name]) for name in fields]
            if any(v < 0 for v in values):
                raise ValueError("Please enter values that are zero or above.")

            model = get_model()
            score = float(model.predict(np.array(values).reshape(1, -1))[0])
            score = max(0, min(10, round(score, 1)))

            if score >= 7:
                verdict, emoji, note = "Lovely wine!", "🍷✨", "A high-quality pour — save a little for a celebration."
            elif score >= 5:
                verdict, emoji, note = "A charming little sip", "🍇", "A balanced everyday wine with room for a little magic."
            else:
                verdict, emoji, note = "A little rough around the edges", "🫧", "This blend may need some improvement in its balance."

            prediction = {"score": score, "verdict": verdict, "emoji": emoji, "note": note}
        except (ValueError, KeyError):
            error = "Please fill every field with a valid number."

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    get_model()
    app.run(debug=True)
