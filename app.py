from flask import Flask, render_template, request
from model import train

app = Flask(__name__)
model, metrics = train()
title = "BMI category classifier"
notice = "Educational dataset labels only. This is not a measured BMI or medical advice. Inputs are not stored by this app."
fields = {
    "Gender": ("Gender in dataset", ["Male", "Female"]),
    "Height": ("Height in cm (140–199)", None),
    "Weight": ("Weight in kg (50–160)", None),
}


def numeric(value, low, high):
    if type(value) not in (str, float, int):
        raise ValueError("Use numbers for height and weight.")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Invalid number.") from None
    if not low <= number <= high:
        raise ValueError(f"Expected a value from {low} to {high}.")
    return number


def predict(data):
    gender = data.get("Gender")
    if type(gender) not in (str, int) or str(gender).lower() not in (
        "male",
        "female",
        "0",
        "1",
    ):
        raise ValueError("Use Male or Female.")
    x = [
        int(str(gender).lower() in ("female", "1")),
        numeric(data.get("Height"), 140, 199),
        numeric(data.get("Weight"), 50, 160),
    ]
    index = int(model.predict([x])[0])
    return {
        "index": index,
        "prediction": [
            "Extremely Weak",
            "Weak",
            "Normal",
            "Overweight",
            "Obesity",
            "Extreme Obesity",
        ][index],
    }


app.config["MAX_CONTENT_LENGTH"] = 16384


def page(**context):
    return render_template(
        "index.html", fields=fields, title=title, notice=notice, **context
    )


@app.get("/")
def home():
    return page()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_api")
def api():
    if not request.is_json:
        return {"error": "Expected application/json"}, 415
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or set(data) != set(fields):
        return {"error": "Expected fields: " + ", ".join(fields)}, 400
    try:
        return predict(data)
    except ValueError as e:
        return {"error": str(e)}, 400


@app.post("/predict")
def form():
    data = request.form if request.method == "POST" else request.args
    try:
        return page(result=predict(data)["prediction"], values=data)
    except ValueError as e:
        return page(error=str(e), values=data), 400


if __name__ == "__main__":
    app.run()
