from flask import Flask, render_template_string, request, jsonify
import pickle
import numpy as np

# --------------------------------------------------
# Initialize Flask app
# --------------------------------------------------
app = Flask(__name__)

# --------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------
with open("house_price_model_xgb.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# --------------------------------------------------
# Target price scaling parameters (from training)
# --------------------------------------------------
PRICE_MEAN = 2.0685581690891475
PRICE_STD = 1.1539561587441385

# --------------------------------------------------
# HTML Template
# --------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>California House Price AI</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">
<style>
* { box-sizing: border-box; font-family: 'Poppins', sans-serif; }
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
}
.glass {
    backdrop-filter: blur(18px);
    background: rgba(255,255,255,0.1);
    padding: 35px;
    border-radius: 20px;
    width: 480px;
    box-shadow: 0 25px 50px rgba(0,0,0,0.5);
}
h1 { text-align: center; margin-bottom: 5px; }
p { text-align: center; font-size: 14px; opacity: 0.85; margin-bottom: 25px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
input {
    padding: 10px;
    border-radius: 8px;
    border: none;
    outline: none;
    font-size: 13px;
}
button {
    width: 100%;
    margin-top: 18px;
    padding: 14px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(135deg, #00c6ff, #0072ff);
    color: white;
    font-size: 16px;
    cursor: pointer;
}
.result {
    margin-top: 25px;
    padding: 18px;
    border-radius: 12px;
    background: rgba(0,255,200,0.15);
    text-align: center;
}
.price { font-size: 22px; font-weight: 600; color: #00ffd5; }
.tag {
    margin-top: 8px;
    font-size: 14px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 20px;
    display: inline-block;
}
.high { background: rgba(255,80,80,0.25); color: #ffb3b3; }
.medium { background: rgba(255,200,0,0.25); color: #ffe28a; }
.low { background: rgba(0,255,140,0.25); color: #8dffd0; }
footer { text-align: center; font-size: 12px; opacity: 0.6; margin-top: 15px; }
</style>
</head>
<body>

<div class="glass">
<h1>🏡 House Price AI</h1>
<p>California Housing • XGBoost Model</p>

<form method="POST">
    <div class="grid">
        <input type="number" step="any" name="MedInc" placeholder="Median Income" required>
        <input type="number" step="any" name="HouseAge" placeholder="House Age" required>
        <input type="number" step="any" name="AveRooms" placeholder="Avg Rooms" required>
        <input type="number" step="any" name="AveBedrms" placeholder="Avg Bedrooms" required>
        <input type="number" step="any" name="Population" placeholder="Population" required>
        <input type="number" step="any" name="AveOccup" placeholder="Avg Occupancy" required>
        <input type="number" step="any" name="Latitude" placeholder="Latitude" required>
        <input type="number" step="any" name="Longitude" placeholder="Longitude" required>
    </div>
    <button type="submit">Predict Price 🚀</button>
</form>

{% if price %}
<div class="result">
    <div class="price">Predicted Price Index: {{ price }}</div>
    <div class="tag {{ label_class }}">{{ label }}</div>
</div>
{% endif %}

<footer>Powered by XGBoost • Built by Abdul Rehman</footer>
</div>

</body>
</html>
"""

# --------------------------------------------------
# Web UI Route
# --------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    price = None
    label = None
    label_class = None

    if request.method == "POST":
        # Collect input features
        features = np.array([[ 
            float(request.form["MedInc"]),
            float(request.form["HouseAge"]),
            float(request.form["AveRooms"]),
            float(request.form["AveBedrms"]),
            float(request.form["Population"]),
            float(request.form["AveOccup"]),
            float(request.form["Latitude"]),
            float(request.form["Longitude"])
        ]])

        # Scale features
        scaled_features = scaler.transform(features)

        # Predict standardized price
        pred_scaled = model.predict(scaled_features)[0]

        # Convert to original price scale
        price_original = float((pred_scaled * PRICE_STD) + PRICE_MEAN)
        price = round(price_original, 2)

        # Assign price category
        if price_original > PRICE_MEAN + PRICE_STD:
            label = "High Price Area 💎"
            label_class = "high"
        elif price_original < PRICE_MEAN - PRICE_STD:
            label = "Low Price Area 🟢"
            label_class = "low"
        else:
            label = "Moderate Price Area 🟡"
            label_class = "medium"

    return render_template_string(
        HTML_TEMPLATE,
        price=price,
        label=label,
        label_class=label_class
    )

# --------------------------------------------------
# JSON API Route
# --------------------------------------------------
@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        data = request.get_json()

        features = np.array([[ 
            float(data["MedInc"]),
            float(data["HouseAge"]),
            float(data["AveRooms"]),
            float(data["AveBedrms"]),
            float(data["Population"]),
            float(data["AveOccup"]),
            float(data["Latitude"]),
            float(data["Longitude"])
        ]])

        scaled_features = scaler.transform(features)
        pred_scaled = model.predict(scaled_features)[0]

        # Convert numpy.float32 → Python float
        price_original = float((pred_scaled * PRICE_STD) + PRICE_MEAN)

        # Price category
        if price_original > PRICE_MEAN + PRICE_STD:
            category = "High Price Area"
        elif price_original < PRICE_MEAN - PRICE_STD:
            category = "Low Price Area"
        else:
            category = "Moderate Price Area"

        return jsonify({
            "predicted_price_index": round(price_original, 3),
            "price_category": category,
            "status": "success"
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "failed"
        }), 400

# --------------------------------------------------
# Run Flask app
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
