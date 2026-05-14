import sqlite3
import os

db_path = 'results/benchmark_results.db'

if not os.path.exists(db_path):
    print(f"Error: Database not found at {db_path}")
    exit(1)

try:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Identify and delete Gemini 2.5 results
    model_id = 'models/gemini-2.5-flash'
    cursor.execute("DELETE FROM results WHERE model = ?", (model_id,))
    
    deleted_count = cursor.rowcount
    conn.commit()
    conn.close()
    
    print(f"Successfully cleared {deleted_count} Gemini records from the database.")
    print("You can now restart your run_gemini.py script.")

except Exception as e:
    print(f"An error occurred: {e}")
