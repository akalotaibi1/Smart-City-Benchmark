import sqlite3
import pandas as pd
import os

db_path = 'results/benchmark_results.db'

if not os.path.exists(db_path):
    print(f"Error: Database not found at {db_path}")
    exit(1)

try:
    conn = sqlite3.connect(db_path)
    
    # Query only Gemini results
    query = "SELECT query_id, run_num, query, response, human_score, latency_ms FROM results WHERE model = 'models/gemini-2.5-flash' ORDER BY query_id, run_num"
    df = pd.read_sql_query(query, conn)
    
    conn.close()
    
    if df.empty:
        print("No Gemini results found in the database yet.")
    else:
        print("\n=== Current Gemini Benchmark Results ===\n")
        # Truncate response for readability
        df['response'] = df['response'].str.slice(0, 100) + "..."
        
        # Display the dataframe
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(df.to_string(index=False))
        
        print(f"\nTotal Gemini runs found: {len(df)}")
        print(f"Average Human Score (Judged): {df['human_score'].mean():.2f}")
        print(f"Average Latency: {df['latency_ms'].mean():.0f}ms")

except Exception as e:
    print(f"An error occurred: {e}")
