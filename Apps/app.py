print("App is starting...")

from flask import Flask, request, render_template
import pickle
import numpy as np

print("Imports done")

app = Flask(__name__)

print("Flask created")

model = pickle.load(open('../Models/model.pkl', 'rb'))

print("Model loaded")

# -----------------------------
# SOC DASHBOARD STORAGE
# -----------------------------
stats = {
    "total": 0,
    "attack": 0,
    "normal": 0
}

logs = []

# NSL-KDD style labels (adjust based on your model training)
label_map = {
    0: "Normal Traffic ✅",
    1: "DoS Attack 🚨",
    2: "Probe Attack 🔍",
    3: "R2L Attack ⚠️",
    4: "U2R Attack 💀"
}

# -----------------------------
# HOME ROUTE
# -----------------------------
@app.route('/')
def home():
    print("Home route accessed")
    return render_template(
        'index.html',
        stats=stats,
        logs=logs
    )

# -----------------------------
# PREDICT ROUTE
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    print("Predict route called")

    try:
        # Convert input safely
        data = [float(x) for x in request.form.values()]
        print("Data received:", data)

        # Ensure correct feature size (NSL-KDD = 41 features)
        if len(data) != 41:
            print(f"Warning: Expected 41 features, got {len(data)}")

        # Fix feature size safely
        data = (data + [0]*41)[:41]

        input_array = np.array(data).reshape(1, -1)

        # Prediction
        prediction = model.predict(input_array)[0]
        print("Prediction:", prediction)

        # Confidence score (if model supports it)
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_array)
            confidence = round(float(np.max(proba)) * 100, 2)

        # Map label
        result = label_map.get(prediction, "Unknown Traffic ❓")

        # Update SOC stats
        stats["total"] += 1

        if prediction == 0:
            stats["normal"] += 1
        else:
            stats["attack"] += 1

        # Store logs
        logs.append({
            "features": data,
            "result": result,
            "confidence": confidence
        })

        print("Result:", result)

        return render_template(
            'index.html',
            prediction_text=f"{result} | Confidence: {confidence}%",
            stats=stats,
            logs=logs
        )

    except Exception as e:
        print("Error:", e)
        return render_template(
            'index.html',
            prediction_text="Error in input ❌",
            stats=stats,
            logs=logs
        )

# -----------------------------
# RUN APP
# -----------------------------
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(host='127.0.0.1', port=5000, debug=False)