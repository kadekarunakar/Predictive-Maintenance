from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import csv
from datetime import datetime

app = Flask(__name__)

MODELS = {
    "Random Forest": "predictive_maintenance_rf_model.pkl",
    "Logistic Regression": "predictive_maintenance_lr_model.pkl",
    "XGboost": "predictive_maintenance_xgb_model.pkl"
}

MODEL_METRICS = {
    "Random Forest": {
        "accuracy": "98.22%",
        "healthy": {"p": "0.99", "r": "0.98", "f": "0.98"},
        "failure": {"p": "0.98", "r": "0.99", "f": "0.98"}
    },
    "Logistic Regression": {
        "accuracy": "88.00%",
        "healthy": {"p": "0.88", "r": "0.89", "f": "0.88"},
        "failure": {"p": "0.89", "r": "0.88", "f": "0.88"}
    },
    "XGboost": {
        "accuracy": "97.79%",
        "healthy": {"p": "0.98", "r": "0.97", "f": "0.98"},
        "failure": {"p": "0.97", "r": "0.98", "f": "0.98"}
    }
}

def log_prediction(data, result, model_name):
    log_file = "maintenance_logs.csv"
    file_exists = os.path.isfile(log_file)
    with open(log_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Timestamp", "Type", "Air_Temp", "Process_Temp", "RPM", "Torque", "Tool_Wear", "Model", "Result"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            data["Type"], data["Air_Temp"], data["Process_Temp"],
            data["RPM"], data["Torque"], data["Tool_Wear"],
            model_name, result
        ])

def get_model_assets(model_name):
    file_path = MODELS.get(model_name)
    if file_path and os.path.exists(file_path):
        return joblib.load(file_path)
    return None

@app.route("/")
def home():
    # Providing empty defaults so the template doesn't crash on first load
    return render_template("index.html", form_data={}, selected_model="Random Forest")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Capture exactly as named in HTML
        form_values = {
            "Type": request.form.get("Type"),
            "Air_Temp": request.form.get("Air_Temp"),
            "Process_Temp": request.form.get("Process_Temp"),
            "RPM": request.form.get("RPM"),
            "Torque": request.form.get("Torque"),
            "Tool_Wear": request.form.get("Tool_Wear")
        }
        selected_model_name = request.form.get("model_choice", "Random Forest")

        assets = get_model_assets(selected_model_name)
        if not assets:
            return render_template("index.html", error=f"Model file missing: {selected_model_name}", form_data=form_values)

        model = assets["model"]
        scaler = assets["scaler"]
        feature_columns = assets["feature_columns"]

        # Convert to float for calculation
        input_df_data = {
            "Air_Temp": float(form_values["Air_Temp"]), 
            "Process_Temp": float(form_values["Process_Temp"]), 
            "RPM": float(form_values["RPM"]),
            "Torque": float(form_values["Torque"]), 
            "Tool_Wear": float(form_values["Tool_Wear"]),
            "Type_H": 1 if form_values["Type"] == "H" else 0,
            "Type_L": 1 if form_values["Type"] == "L" else 0,
            "Type_M": 1 if form_values["Type"] == "M" else 0
        }

        df = pd.DataFrame([input_df_data]).reindex(columns=feature_columns, fill_value=0)
        df_scaled = scaler.transform(df)

        prediction = model.predict(df_scaled)[0]
        probability = model.predict_proba(df_scaled)[0][1]
        
        risk_percent = int(probability * 100)
        health_percent = 100 - risk_percent

        status_class = "danger" if prediction == 1 else "success"
        status_icon = "fa-exclamation-triangle" if prediction == 1 else "fa-check-circle"
        prediction_text = "Machine Failure Detected" if prediction == 1 else "Machine Operating Normally"
        prediction_detail = f"Analysis completed via {selected_model_name}."

        log_prediction(form_values, prediction_text, selected_model_name)

        return render_template(
            "index.html",
            prediction_text=prediction_text,
            prediction_detail=prediction_detail,
            status_class=status_class,
            status_icon=status_icon,
            risk_percent=risk_percent,
            health_percent=health_percent,
            form_data=form_values, # Pass back the same keys
            selected_model=selected_model_name,
            metrics=MODEL_METRICS.get(selected_model_name)
        )

    except Exception as e:
        return render_template("index.html", error=str(e), form_data=request.form)

@app.route("/history")
def history():
    log_file = "maintenance_logs.csv"
    history_data = pd.read_csv(log_file).iloc[::-1].to_dict(orient="records") if os.path.exists(log_file) else []
    return render_template("history.html", history=history_data)

if __name__ == "__main__":
    app.run(debug=True)