from flask import Flask, render_template, request

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)

app = application


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")
    else:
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
