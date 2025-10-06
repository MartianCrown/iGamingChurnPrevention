import pandas as pd
import numpy as np
import mysql.connector
from faker import Faker
from datetime import datetime, timedelta
import random

# --- 1. CONFIGURE YOUR MYSQL CONNECTION ---
# Import the password securely from the configuration file
from config.db_config import MYSQL_PASSWORD 

DB_CONFIG = {
    "host": "localhost",
    "user": "root", 
    "password": MYSQL_PASSWORD, 
    "database": "sportsbook_db"
}

# --- 2. CONFIGURATION & SETUP ---
NUM_USERS = 3000
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime.now()
fake = Faker()
data = []

# Function to get a random datetime object between two datetimes
def random_datetime(start, end):
    return start + (end - start) * random.random()

# --- 3. DATA GENERATION LOGIC ---

print(f"Generating data for {NUM_USERS} users...")

for i in range(NUM_USERS):
    user_id = f'SPB{1000 + i}'
    
    # Sign up date (must be a datetime object for subsequent arithmetic)
    signup_datetime = random_datetime(START_DATE, END_DATE - timedelta(days=30))
    signup_date = signup_datetime.date() # Date object for DB insertion
    
    # Simulate High-Value (70%) vs. Low-Value/Lapsed (30%)
    is_high_value = random.random() < 0.7 
    
    # --- RECENCY/ACTIVITY LOGIC (FIXED) ---
    if is_high_value:
        # High Value: Logged in and wagered recently
        last_login_datetime = random_datetime(END_DATE - timedelta(days=20), END_DATE)
        
        # Start wager range is slightly before or on the last login date
        start_wager_range = last_login_datetime - timedelta(days=5) 
        last_wager_datetime = random_datetime(start_wager_range, END_DATE)
    else:
        # Low Value/Lapsed: Last activity is older
        last_login_datetime = random_datetime(signup_datetime, END_DATE - timedelta(days=60))
        
        # Wager date must be before or on the last login date
        last_wager_datetime = random_datetime(signup_datetime, last_login_datetime)

    # Convert the final results to simple date objects for MySQL insertion
    last_login_date = last_login_datetime.date()
    last_wager_date = last_wager_datetime.date()
    
    # --- MONETARY/FREQUENCY LOGIC ---
    if is_high_value:
        deposit_sum = round(random.uniform(500, 10000), 2)
        total_wagers = random.randint(50, 500)
    else:
        deposit_sum = round(random.uniform(50, 400), 2)
        total_wagers = random.randint(5, 40)
        
    no_of_deposits = random.randint(1, int(total_wagers / 5) + 1)
    
    # --- WITHDRAWAL & PROFIT LOGIC ---
    # Withdrawal logic: Correlated with deposit_sum
    withdrawal_sum = round(deposit_sum * random.uniform(0.1, 0.9), 2)
    no_of_withdrawals = random.randint(0, no_of_deposits)
    
    # Casino's Profit: Simplified (Deposit - Withdrawal)
    Profit_by_user = round(deposit_sum - withdrawal_sum, 2)

    # Current Wallet: Small amount, higher for high-value users
    current_wallet_amount = round(random.uniform(0, 100) + (random.uniform(100, 500) if is_high_value else 0), 2)
    
    # Bonus earned based on deposit sum
    bonus_earned = round(deposit_sum * random.uniform(0.01, 0.05), 2)

    # --- DERIVED METRICS ---
    # Handle division by zero for derived averages
    average_wager_amount = round(deposit_sum / total_wagers, 2) if total_wagers > 0 else 0.00
    average_deposit = round(deposit_sum / no_of_deposits, 2) if no_of_deposits > 0 else 0.00
    average_withdrawal = round(withdrawal_sum / no_of_withdrawals, 2) if no_of_withdrawals > 0 else 0.00
    
    # --- CHURN LABEL SIMULATION (CRITICAL for ML) ---
    churn_label = False
    # Churned if inactive for a long time AND low current value
    if (datetime.now().date() - last_login_date).days > 90 and \
       current_wallet_amount < 10 and \
       total_wagers < 50:
        churn_label = True

    # --- APPEND DATA ---
    data.append([
        user_id, signup_date, last_login_date, total_wagers, last_wager_date,
        no_of_deposits, deposit_sum, bonus_earned, no_of_withdrawals, withdrawal_sum,
        Profit_by_user, current_wallet_amount, average_wager_amount, average_deposit,
        average_withdrawal, churn_label, 'Unsegmented', 0.0000, None 
    ])

# Create DataFrame for review (not strictly necessary for insertion, but good for debugging)
df = pd.DataFrame(data, columns=[
    'user_id', 'signup_date', 'last_login_date', 'total_wagers', 'last_wager_date',
    'no_of_deposits', 'deposit_sum', 'bonus_earned', 'no_of_withdrawals', 'withdrawal_sum',
    'Profit_by_user', 'current_wallet_amount', 'average_wager_amount', 'average_deposit',
    'average_withdrawal', 'churn_label', 'segment_value', 'churn_probability', 'last_campaign_date'
])

print("Data generation complete. Preparing to insert into MySQL...")

# --- 4. MYSQL INSERTION ---

try:
    # Connect to the MySQL database
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()

    # Define the INSERT statement
    columns = ", ".join(df.columns)
    # The 'None' values in the list will correctly map to NULL in MySQL DATE/DEFAULT fields
    placeholders = ", ".join(["%s"] * len(df.columns)) 
    sql_insert = f"INSERT INTO users ({columns}) VALUES ({placeholders})"

    # Prepare data for insertion (convert Pandas types to native Python types)
    insert_data = [tuple(row) for row in df.values]
    
    # Execute the insertion
    cursor.executemany(sql_insert, insert_data)
    conn.commit()
    
    print(f"\nSUCCESS: Inserted {cursor.rowcount} records into the 'users' table.")
    
except mysql.connector.Error as err:
    print(f"\nMySQL Error: {err}")
    print("Please check your DB_CONFIG, the existence of the 'sportsbook_db' database, and the 'users' table structure.")

finally:
    if 'conn' in locals() and conn.is_connected():
        cursor.close()
        conn.close()
        print("MySQL connection closed.")