from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import json
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model/hr_pipeline.pkl"
INFO_PATH = "model/model_info.json"

pipeline = None
model_info = None

def load_model():
    global pipeline, model_info
    try:
        pipeline = joblib.load(MODEL_PATH)
        
        if os.path.exists(INFO_PATH):
            with open(INFO_PATH, "r") as f:
                model_info = json.load(f)
        
        print("Model Pipeline loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

# Load on startup
load_model()

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "api": "HR Resume Screening API",
        "version": "3.0.0 (Hybrid Model)",
        "status": "Online",
        "model_loaded": pipeline is not None
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": pipeline is not None
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Input JSON:
    {
        "job_role": "Data Scientist",
        "skills": "Python, SQL",
        "education": "Master's",
        "experience": 5,
        "certifications": "AWS",
        "projects_count": 8,
        "salary": 90000,
        "ai_score": 85  <-- Optional: Only if you kept this feature
    }
    """
    try:
        if not pipeline:
            return jsonify({"error": "Model not loaded"}), 500

        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400

        # 1. Prepare Data Frame
        input_df = pd.DataFrame({
            'Job Role': [data.get("job_role", "Unknown")],
            'Skills': [data.get("skills", "")],
            'Education': [data.get("education", "Unknown")],
            'Certifications': [data.get("certifications", "None")],
            'Experience (Years)': [data.get("experience", 0)],
            'Projects Count': [data.get("projects_count", 0)],
            'Salary Expectation ($)': [data.get("salary", 60000)], 
        })

        input_df['text_features'] = (
            input_df['Job Role'] + " " + 
            input_df['Skills'] + " " + 
            input_df['Certifications'] + " " + 
            input_df['Education']
        )

        # 3. Predict
        prediction_cls = pipeline.predict(input_df)[0]
        prediction_prob = pipeline.predict_proba(input_df)[0]

        # Map 1/0 to Hire/Reject
        decision = "Hire" if prediction_cls == 1 else "Reject"
        confidence = round(float(max(prediction_prob)) * 100, 2)

        return jsonify({
            "decision": decision,
            "confidence": confidence,
            "probabilities": {
                "Hire": round(float(prediction_prob[1]), 4),
                "Reject": round(float(prediction_prob[0]), 4)
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)