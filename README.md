# BMI category classification · Flask and scikit-learn

Educational reproduction of labels in the original Bmi_male_female.csv, not a clinical tool or a numerical BMI calculator. Do not use for health decisions. Use synthetic examples only.

## Review of 4780533
The original handlers relied on dictionary order, truncated decimals, returned a NumPy scalar to Flask and loaded a version-dependent pickle. The old scripts duplicated the app and had no holdout. The new app uses named fields, numeric checks, native JSON values, one entry point and in-memory training. It retains the original dataset's two gender codes and limits inputs to the observed ranges. The dataset source, usage rights and representativeness are not independently verified. Check them before redistribution.

## Evaluation
Removed 11 duplicate rows from 500 before a stratified split (seed 42). The scaler and five-neighbor classifier fit only 391 training examples. On 98 untouched examples, 84 predictions matched dataset labels (85.71%) against 39 for the majority baseline (39.80%). This single split cannot establish clinical validity.

## POST /predict_api
~~~json
{"Gender":"Male","Height":174,"Weight":96}
~~~
Gender accepts Male or Female, or dataset codes 0 and 1. Height is 140–199 cm and Weight is 50–160 kg. The response is now an object with index (0–5) and prediction (dataset label), replacing the old scalar. Update API clients accordingly. Use app:app instead of server:server.

## Run locally (Python 3.12)
From this folder on Windows PowerShell:
~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe model.py
.\.venv\Scripts\python.exe app.py
~~~
Open http://127.0.0.1:5000/ and stop with Ctrl+C. Run one project at a time. On Linux use python3.12 -m venv .venv and .venv/bin/python instead. The bundled CSV trains in memory on startup. No keys or model downloads needed. GET /health returns status ok. POST /predict accepts form data. Send JSON to /predict_api with the exact field names shown above. Validation failures return 400, wrong media type 415, oversized requests 413. The development server is for local use only.
