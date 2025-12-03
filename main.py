from flask import Flask, request, jsonify
from flask_cors import CORS  
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Enable CORS for all routes (Allows Lovable to talk to this API)
CORS(app) 

# --- Load Models ---
# We use a global variable to check if they loaded correctly
model_objects = {}

try:
    model_objects['model'] = joblib.load('best_random_forest_model.pkl')
    model_objects['preprocessor'] = joblib.load('preprocessor.pkl')
    model_objects['label_encoder'] = joblib.load('label_encoder.pkl')
    model_objects['selector'] = joblib.load('feature_selector.pkl')
    print("✅ All model components loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model components: {e}")
    # We don't exit, so the server can still start and report the error

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint to verify server is running."""
    return jsonify({
        "status": "online",
        "message": "Water Quality API is running correctly"
    })

@app.route('/predict', methods=['POST'])
def predict():
    # Check if models loaded
    if not model_objects.get('model'):
        return jsonify({'error': 'Model components failed to load on server startup.'}), 500

    try:
        # 1. Get data
        raw_data = request.get_json(force=True)
        
        # 2. Convert to DataFrame
        sample_raw_df = pd.DataFrame([raw_data])
        
        # 3. Clean columns (Strip whitespace)
        sample_raw_df.columns = sample_raw_df.columns.str.strip()
        
        # 4. Remove Date/Region if they exist (Matches your training logic)
        for col in ['Date', 'Region']:
            if col in sample_raw_df.columns:
                sample_raw_df = sample_raw_df.drop(col, axis=1)

        # 5. Pipeline Transformation
        # Note: 'raw_data' must contain ALL columns expected by the preprocessor
        sample_preprocessed = model_objects['preprocessor'].transform(sample_raw_df)
        sample_selected_X = model_objects['selector'].transform(sample_preprocessed)
        
        # 6. Predict
        prediction_encoded = model_objects['model'].predict(sample_selected_X)
        prediction_proba = model_objects['model'].predict_proba(sample_selected_X)
        
        # 7. Decode
        prediction_label = model_objects['label_encoder'].inverse_transform(prediction_encoded)
        
        return jsonify({
            'risk_level': prediction_label[0],  # This is what Lovable needs
            'confidence': float(np.max(prediction_proba)),
            'raw_encoded': int(prediction_encoded[0])
        })

    except Exception as e:
        return jsonify({'error': str(e), 'message': 'Ensure input JSON keys match CSV column names exactly.'}), 400

if __name__ == '__main__':
    # Use standard port 5000 or the environment's port
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)