from flask import Flask, request, jsonify
import joblib
import pandas as pd
import mysql.connector
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)
# Load the saved model pipeline
try:
    MODEL_PIPELINE = joblib.load('churn_model_pipeline.pkl')
    print("SUCCESS: Churn model pipeline loaded.")
except FileNotFoundError:
    print("ERROR: 'churn_model_pipeline.pkl' not found. Run predict_churn.py first.")
    MODEL_PIPELINE = None

# --- CONFIGURATION (Duplicate from previous scripts) ---
try:
    from config.db_config import MYSQL_PASSWORD 
except ImportError:
    MYSQL_PASSWORD = 'DUMMY_PASSWORD' 

DB_CONFIG = {
    "host": "localhost",
    "user": "root", 
    "password": MYSQL_PASSWORD, 
    "database": "sportsbook_db"
}

# Function to fetch and prepare features for a single user
def get_user_features(user_id):
    """Fetches necessary features for a single user from MySQL."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        sql_query = f"""
            SELECT 
                last_login_date, total_wagers, Profit_by_user, 
                average_wager_amount, current_wallet_amount, segment_value
            FROM users 
            WHERE user_id = '{user_id}';
        """
        df = pd.read_sql(sql_query, conn)
        conn.close()
        
        if df.empty:
            return None

        # Feature Engineering (Recency calculation, matching the training script)
        TODAY = datetime.now()
        df['last_login_date'] = pd.to_datetime(df['last_login_date'], errors='coerce')
        time_difference = TODAY - df['last_login_date']
        
        MAX_INACTIVITY = 500 
        df['Days_Since_Last_Login'] = time_difference.dt.days.fillna(MAX_INACTIVITY)
        
        # Drop temporary columns and reorder features to match model input expectation
        features = df.drop(columns=['last_login_date'])
        
        # Ensure the column order is consistent with the model's training features (X_full in predict_churn.py)
        # The correct order is: ['total_wagers', 'Profit_by_user', 'average_wager_amount', 'current_wallet_amount', 'segment_value', 'Days_Since_Last_Login']
        # The model's internal preprocessor handles the exact order, but we must ensure required columns are present.
        
        return features

    except mysql.connector.Error as err:
        print(f"MySQL Error: {err}")
        return None

@app.route('/predict', methods=['GET'])
def predict_churn():
    """API endpoint to get the churn score for a given user_id."""
    user_id = request.args.get('user_id')
    
    if not user_id:
        return jsonify({"error": "Missing user_id parameter"}), 400
    
    if not MODEL_PIPELINE:
        return jsonify({"error": "ML Model not loaded."}), 500

    # 1. Fetch data for the specific user
    user_data = get_user_features(user_id)
    
    if user_data is None or user_data.empty:
        return jsonify({"error": f"User ID {user_id} not found."}), 404

    # 2. Predict probability (the output is a probability array for [class 0, class 1])
    try:
        churn_prob_array = MODEL_PIPELINE.predict_proba(user_data)
        churn_score = round(churn_prob_array[0][1], 4) # Extract probability of class 1 (churn)
        
        # 3. Decision Logic for Make.com (P-LOW, P-MID, P-HIGH)
        if churn_score >= 0.90:
            intervention_stage = 'P-HIGH'
            offer_details = '$25 Free Bet (Win-Back)'
        elif churn_score >= 0.75:
            intervention_stage = 'P-MID'
            offer_details = '5% Deposit Match (Up to $50)'
        elif churn_score >= 0.50:
            intervention_stage = 'P-LOW'
            offer_details = 'Responsible Gaming Email'
        else:
            intervention_stage = 'Active/Monitor'
            offer_details = 'No immediate action'
        
        return jsonify({
            "user_id": user_id,
            "churn_probability": churn_score,
            "intervention_stage": intervention_stage,
            "recommended_offer": offer_details
        })
    
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"error": f"Prediction failed for user {user_id}: {str(e)}"}), 500


if __name__ == '__main__':
    # You will run this API locally on port 5000
    print("Starting Flask API. Access prediction endpoint at: http://127.0.0.1:5000/predict?user_id=SPB1001")
    app.run(debug=True, use_reloader=False)