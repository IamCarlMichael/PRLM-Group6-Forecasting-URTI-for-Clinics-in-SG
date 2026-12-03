from flask import Flask, Response, render_template, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

PREDICTION_REQUESTS = Counter(
    "urti_prediction_requests_total",
    "Total prediction requests handled by the Flask app",
)
PREDICTION_ERRORS = Counter(
    "urti_prediction_errors_total",
    "Total prediction request failures",
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    try:
        PREDICTION_REQUESTS.inc()
        data = CustomData(
            clinic_id=request.form.get("clinic_id"),
            region=request.form.get("region"),
            week_of_year=int(request.form.get("week_of_year")),
            temperature=float(request.form.get("temperature")),
            humidity=float(request.form.get("humidity")),
            rainfall=float(request.form.get("rainfall")),
            psi=int(request.form.get("psi")),
            school_holiday=request.form.get("school_holiday"),
            prev_week_cases=int(request.form.get("prev_week_cases")),
        )

        pred_df = data.get_data_as_data_frame()
        print(pred_df)

        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)
        return render_template("home.html", results=round(float(results[0]), 2))
    except Exception:
        PREDICTION_ERRORS.inc()
        raise


@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
