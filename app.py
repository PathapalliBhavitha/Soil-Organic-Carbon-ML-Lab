
from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Load dataset
data = pd.read_csv("data.csv")

# Features and target
features = [
    "pH",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
    "Moisture",
    "Temperature"
]

X = data[features]
y = data["Organic_Carbon"]

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = {
            "pH": float(request.form["ph"]),
            "Nitrogen": float(request.form["nitrogen"]),
            "Phosphorus": float(request.form["phosphorus"]),
            "Potassium": float(request.form["potassium"]),
            "Moisture": float(request.form["moisture"]),
            "Temperature": float(request.form["temperature"])
        }

        input_data = pd.DataFrame([values])
        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction=round(float(prediction), 3),
            submitted=True
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numerical values."
        )


if __name__ == "__main__":
    app.run(debug=True)
