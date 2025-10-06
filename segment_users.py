import pandas as pd
import numpy as np
import mysql.connector
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- CONFIGURATION ---
try:
    # Import the password securely from the configuration file
    from config.db_config import MYSQL_PASSWORD 
except ImportError:
    print("FATAL ERROR: Could not find 'config/db_config.py'. Please create it and define MYSQL_PASSWORD.")
    MYSQL_PASSWORD = 'DUMMY_PASSWORD' 

DB_CONFIG = {
    "host": "localhost",
    "user": "root", 
    "password": MYSQL_PASSWORD, 
    "database": "sportsbook_db"
}

# --- 1. DATA EXTRACTION & FEATURE ENGINEERING ---

def fetch_and_prepare_data(config):
    """Fetches data from MySQL and prepares features for clustering."""
    print("1. Connecting to MySQL and fetching data...")
    try:
        conn = mysql.connector.connect(**config)
        
        # SQL to fetch relevant columns
        sql_query = f"""
            SELECT 
                user_id,
                last_login_date,
                total_wagers,
                Profit_by_user,
                average_wager_amount
            FROM users;
        """
        df = pd.read_sql(sql_query, conn)
        conn.close()
    except mysql.connector.Error as err:
        print(f"Error fetching data: {err}")
        return None, None

    # Calculate Recency: Days Since Last Login
    TODAY = datetime.now() # Use full datetime for robust subtraction

    # *** FINAL FIX: Robust date handling for NULLs/mixed types ***
    # 1. Force conversion, making invalid dates NaT (Not a Time)
    df['last_login_date'] = pd.to_datetime(df['last_login_date'], errors='coerce')
    
    # 2. Calculate the time difference (creates a Timedelta object)
    time_difference = TODAY - df['last_login_date']

    # 3. Convert Timedelta to days. Fill NaT values (where last_login_date was NULL).
    # We assign a very high inactivity value (e.g., 500 days) to missing dates, treating them as extreme churn risks.
    MAX_INACTIVITY = 500 
    df['Days_Since_Last_Login'] = time_difference.dt.days.fillna(MAX_INACTIVITY)
    
    # Select features for clustering
    df_clustering = df[[
        'Days_Since_Last_Login', 
        'total_wagers', 
        'Profit_by_user', 
        'average_wager_amount'
    ]].copy()

    # Handle zeros in log transformation by adding a small constant
    epsilon = 1e-5 
    
    # --- Feature Transformation ---
    # Log transformation for total_wagers
    df_clustering['total_wagers_log'] = np.log(df_clustering['total_wagers'] + epsilon) 
    
    # Log transformation for Profit_by_user, preserving the sign
    df_clustering['Profit_by_user_log'] = np.log(df_clustering['Profit_by_user'].abs() + epsilon) * np.sign(df_clustering['Profit_by_user'])
    
    # Log transformation for average_wager_amount
    df_clustering['average_wager_amount_log'] = np.log(df_clustering['average_wager_amount'].clip(lower=epsilon))
    
    # Define final features for the model
    features = [
        'Days_Since_Last_Login', 
        'total_wagers_log', 
        'Profit_by_user_log', 
        'average_wager_amount_log'
    ]
    X = df_clustering[features].values
    
    # Standardization: Scale all features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Data prepared. Shape: {X_scaled.shape}")
    return df, X_scaled

# --- 2. IMPLEMENT K-MEANS CLUSTERING ---

def determine_optimal_k(X_scaled, max_k=10):
    """Uses the Elbow Method to suggest an optimal number of clusters (K)."""
    print("2. Determining optimal K (Elbow Method)...")
    
    sse = {} 
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10) 
        kmeans.fit(X_scaled)
        sse[k] = kmeans.inertia_

    # Plotting the Elbow Method result
    plt.figure(figsize=(8, 5))
    plt.plot(list(sse.keys()), list(sse.values()), marker='o', linestyle='--')
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (SSE)")
    plt.title("Elbow Method for Optimal K")
    plt.grid(True)
    plt.show() # 

    # Choosing K=4 based on common RFM best practice and typical plot shape
    OPTIMAL_K = 4 
    print(f"  -> Displayed Elbow Plot. Proceeding with K={OPTIMAL_K} for this demonstration.")
    return OPTIMAL_K

def run_clustering(X_scaled, df, k):
    """Trains the K-Means model and assigns cluster labels."""
    print(f"3. Running K-Means with K={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    return df

# --- 3. INTERPRET AND NAME SEGMENTS ---

def interpret_and_name_segments(df):
    """Analyzes cluster centers and assigns meaningful business names."""
    print("4. Interpreting and Naming Segments...")
    
    # Group data by cluster and calculate mean of the raw (non-log) features
    cluster_profiles = df.groupby('Cluster').agg({
        'Days_Since_Last_Login': 'mean',
        'total_wagers': 'mean',
        'Profit_by_user': 'mean',
        'average_wager_amount': 'mean',
        'Cluster': 'count'
    }).rename(columns={'Cluster': 'User_Count'})

    print("\n--- Cluster Profiles (Mean Values) ---")
    print(cluster_profiles.sort_values(by='Profit_by_user', ascending=False).round(2))

    # --- HEURISTIC MAPPING TO NAMES ---
    segment_names = {}
    
    # 1. VIP High-Rollers: Highest Profit_by_user
    vip_cluster_id = cluster_profiles['Profit_by_user'].idxmax()
    segment_names[vip_cluster_id] = 'VIP High-Rollers'
    
    # 2. Lapsed/Churn Risk: Highest Days_Since_Last_Login
    lapsed_cluster_id = cluster_profiles['Days_Since_Last_Login'].idxmax()
    if lapsed_cluster_id == vip_cluster_id:
         lapsed_cluster_id = cluster_profiles.drop(vip_cluster_id)['Days_Since_Last_Login'].idxmax()
    segment_names[lapsed_cluster_id] = 'Lapsed/Churn Risk'
    
    # 3 & 4. Remaining Clusters (Active vs. Potential/Hibernating)
    remaining_clusters = [c for c in cluster_profiles.index if c not in segment_names]
    
    remaining_profiles = cluster_profiles.loc[remaining_clusters].sort_values(by='total_wagers', ascending=False)
    
    if len(remaining_clusters) >= 1:
        segment_names[remaining_profiles.index[0]] = 'Active Engagers'
    if len(remaining_clusters) >= 2:
        segment_names[remaining_profiles.index[1]] = 'Hibernating (High Potential)'
    
    
    # Map the new names back to the DataFrame
    df['segment_value'] = df['Cluster'].map(segment_names)
    
    print("\n--- Final Segment Distribution ---")
    print(df['segment_value'].value_counts())
    
    return df

# --- 4. UPDATE MYSQL ---

def update_mysql(df, config):
    """Updates the 'segment_value' column in MySQL with the cluster names."""
    print("5. Updating MySQL database with new segment values...")
    try:
        conn = mysql.connector.connect(**config)
        cursor = conn.cursor()
        
        # Prepare batch of UPDATE statements
        df_valid = df[df['segment_value'].notna()] 
        update_data = [(row['segment_value'], row['user_id']) 
                       for index, row in df_valid.iterrows()]
        
        sql_update = "UPDATE users SET segment_value = %s WHERE user_id = %s;"
        
        cursor.executemany(sql_update, update_data)
        conn.commit()
        
        print(f"\nSUCCESS: Updated segment_value for {cursor.rowcount} users.")
        
    except mysql.connector.Error as err:
        print(f"Error updating data: {err}")
    except Exception as e:
        print(f"An unexpected error occurred during MySQL update: {e}")
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    df, X_scaled = fetch_and_prepare_data(DB_CONFIG)
    
    if df is not None and X_scaled is not None:
        optimal_k = determine_optimal_k(X_scaled) 
        
        df_clustered = run_clustering(X_scaled, df, optimal_k)
        
        df_segmented = interpret_and_name_segments(df_clustered)
        
        update_mysql(df_segmented, DB_CONFIG)
        
        print("\nPhase II: Customer Segmentation is COMPLETE.")
    else:
        print("\nPhase II failed due to data connection/preparation errors.")