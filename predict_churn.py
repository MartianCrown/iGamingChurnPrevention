import pandas as pd
import numpy as np
import mysql.connector
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib # To save the model for later use (Make.com/API)

# --- CONFIGURATION ---
try:
    from config.db_config import MYSQL_PASSWORD 
except ImportError:
    print("FATAL ERROR: Could not find 'config/db_config.py'.")
    MYSQL_PASSWORD = 'DUMMY_PASSWORD' 

DB_CONFIG = {
    "host": "localhost",
    "user": "root", 
    "password": MYSQL_PASSWORD, 
    "database": "sportsbook_db"
}

# --- 1. DATA EXTRACTION & PREPARATION ---

def fetch_and_prepare_data(config):
    """Fetches data from MySQL and prepares features for classification."""
    print("1. Connecting to MySQL and fetching data...")
    try:
        conn = mysql.connector.connect(**config)
        
        # CORRECTED SQL: Select only existing columns
        sql_query = f"""
            SELECT 
                user_id,
                last_login_date,
                total_wagers,
                Profit_by_user,
                average_wager_amount,
                current_wallet_amount,
                segment_value,
                churn_label
            FROM users;
        """
        df = pd.read_sql(sql_query, conn)
        conn.close()
    except mysql.connector.Error as err:
        print(f"Error fetching data: {err}")
        return None
    
    # Calculate Recency: Days Since Last Login (Derived in Pandas)
    TODAY = datetime.now()
    df['last_login_date'] = pd.to_datetime(df['last_login_date'], errors='coerce')
    time_difference = TODAY - df['last_login_date']
    
    # Fill NULL dates with max inactivity
    MAX_INACTIVITY = 500 
    df['Days_Since_Last_Login'] = time_difference.dt.days.fillna(MAX_INACTIVITY)
    
    # Define features (X) and target (y)
    # The churn_label is our target variable (1=Churned, 0=Active)
    X = df.drop(columns=['user_id', 'last_login_date', 'churn_label']) 
    y = df['churn_label'].astype(int)
    
    print(f"Data prepared for ML. Shape: {X.shape}")
    return X, y, df[['user_id']] # Return user_id separately for final update

# --- 2. MODEL TRAINING AND EVALUATION ---

def train_and_evaluate_model(X, y):
    """Trains a Random Forest model and evaluates performance."""
    print("2. Training Random Forest Churn Prediction Model...")
    
    # Define Column Transformers for preprocessing
    numeric_features = [
        'Days_Since_Last_Login', 
        'total_wagers', 
        'Profit_by_user', 
        'average_wager_amount', 
        'current_wallet_amount'
    ]
    categorical_features = ['segment_value']
    
    # Create the preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Create the full modeling pipeline (Preprocessing + Model)
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
    ])
    
    # Split data into training and testing sets (70/30 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Train the model
    model_pipeline.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1] # Probability of churn (class 1)
    
    print("\n--- Model Evaluation ---")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"AUC Score (Probability Metric): {roc_auc_score(y_test, y_prob):.4f}")
    
    # Save the model and preprocessor for future use
    joblib.dump(model_pipeline, 'churn_model_pipeline.pkl')
    print("\nModel saved as 'churn_model_pipeline.pkl'.")
    
    return model_pipeline

# --- 3. PREDICT AND UPDATE MYSQL ---

def predict_and_update_mysql(model, X_full, user_ids_df, config):
    """Generates churn probability scores for all users and updates the database."""
    print("\n3. Generating predictions and updating MySQL...")
    
    # Predict churn probability for all users (X_full is the complete dataset)
    churn_probabilities = model.predict_proba(X_full)[:, 1]
    
    # Create a DataFrame for updating
    update_df = user_ids_df.copy()
    update_df['churn_probability'] = churn_probabilities
    
    try:
        conn = mysql.connector.connect(**config)
        cursor = conn.cursor()
        
        # Prepare batch UPDATE statements
        update_data = [(row['churn_probability'], row['user_id']) 
                       for index, row in update_df.iterrows()]
        
        sql_update = "UPDATE users SET churn_probability = %s WHERE user_id = %s;"
        
        cursor.executemany(sql_update, update_data)
        conn.commit()
        
        print(f"SUCCESS: Updated churn_probability for {cursor.rowcount} users.")
        
    except mysql.connector.Error as err:
        print(f"Error updating data: {err}")
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    X_full, y_full, user_ids_df = fetch_and_prepare_data(DB_CONFIG)
    
    if X_full is not None:
        churn_model = train_and_evaluate_model(X_full, y_full)
        predict_and_update_mysql(churn_model, X_full, user_ids_df, DB_CONFIG)
        
        print("\nPhase III: Predictive Modeling is COMPLETE.")
        
        # Verification SQL
        print("\n--- Verification SQL (Run this in MySQL) ---")
        print("""
SELECT 
    segment_value, 
    COUNT(*) AS User_Count, 
    ROUND(AVG(churn_probability), 4) AS Avg_Churn_Risk
FROM users
GROUP BY segment_value
ORDER BY Avg_Churn_Risk DESC;
        """)