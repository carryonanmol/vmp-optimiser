# train_model.py

import pandas as pd
import psycopg2
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def connect_to_db():
    """Establishes a connection to the PostgreSQL database."""
    try:
        # !!! IMPORTANT: Fill in your password below !!!
        conn = psycopg2.connect(
            dbname="vmp_optimizer_db",
            user="postgres",              # Your PostgreSQL username
            password="anmol",     # Your PostgreSQL password
            host="localhost",
            port="5432"
        )
        return conn
    except psycopg2.OperationalError as e:
        print(f"Could not connect to the database: {e}")
        return None

def train_model():
    """Fetches data, trains a model, and saves it."""
    conn = connect_to_db()
    if not conn:
        return

    print("Fetching data from the database...")
    sql_query = "SELECT pm_id, cpu_usage_ghz, log_time FROM usage_logs ORDER BY pm_id, log_time;"
    df = pd.read_sql_query(sql_query, conn)
    conn.close()

    if df.empty:
        print("No data found in usage_logs. Please run simulator.py first.")
        return

    print("Data fetched successfully. Preparing data for training...")
    
    # --- Feature Engineering ---
    # We want to predict the next CPU usage based on the current one.
    df['next_cpu_usage'] = df.groupby('pm_id')['cpu_usage_ghz'].shift(-1)
    df.dropna(inplace=True)

    # --- Model Training ---
    X = df[['cpu_usage_ghz']] # The feature (current CPU)
    y = df['next_cpu_usage']  # The target (next CPU)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Training a Linear Regression model on {len(X_train)} samples...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # --- Model Evaluation ---
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"\nModel training complete.")
    print(f"Mean Squared Error (MSE) on test data: {mse:.4f}")

    # --- Save the Model ---
    model_filename = 'cpu_predictor.pkl'
    joblib.dump(model, model_filename)
    print(f"Model saved to '{model_filename}'")


if __name__ == "__main__":
    train_model()