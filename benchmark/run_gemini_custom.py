import sys
import os
import json
import time

# Add parent directory to path to import backend/models
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.base_runner import setup_db, is_already_run, save_result, DATASET_PATH, RUNS_PER_MODEL
from backend.router import run_query
from benchmark.evaluator import evaluate_response
from models.gemini_connector import refresh_client

MODEL_NAME = "models/gemini-3.1-flash-lite-preview"

def run_manual_gemini():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}.")
        return

    with open(DATASET_PATH, 'r') as f:
        dataset = json.load(f)

    conn = setup_db()
    total_runs = len(dataset) * RUNS_PER_MODEL
    
    print("\n=== Gemini Manual 'Super-Stable' Runner ===")
    print("Mode: Interactive Key per Request | Retry on Failure | Save only Success")
    print("="*50)

    for item in dataset:
        for run_num in range(1, RUNS_PER_MODEL + 1):
            
            # Check if this specific query/run is already in the DB
            if is_already_run(conn, item["id"], MODEL_NAME, run_num):
                continue
            
            success = False
            while not success:
                print(f"\n[TARGET] {item['id']} | Run {run_num}/3")
                api_key = input("Enter Gemini API Key (or type 'exit' to stop): ").strip()
                
                if api_key.lower() == 'exit':
                    print("Exiting. Database remains synchronized with last successful run.")
                    conn.close()
                    return
                    
                if not api_key:
                    print("Invalid key. Please provide a key.")
                    continue

                # 1. Update the client with the user's provided key
                refresh_client(api_key)

                print(f"  Executing {item['id']}...")
                
                # 2. Run Query
                # We use a 1s delay here just to be safe, but you're mainly limited by your typing speed
                snapshot_obj = run_query(MODEL_NAME, item["query"], query_id=item["id"], run_num=run_num)
                snapshot = snapshot_obj.to_dict()
                
                # 3. Check for Success
                if snapshot.get("error"):
                    print(f"  [FAILURE] {snapshot['error']}")
                    print("  Re-prompting for key to retry this query...")
                else:
                    print("  [SUCCESS] Response received.")
                    
                    # 4. Evaluate (Runs on Groq/Llama-3.1-8B)
                    eval_scores = evaluate_response(item["query"], item["ground_truth"], snapshot["response"])
                    
                    # 5. Save ONLY on success
                    save_result(conn, item, MODEL_NAME, run_num, snapshot, eval_scores)
                    print(f"  [SAVED] {item['id']} Run {run_num} results secured in Database.")
                    success = True

    print("\n" + "="*50)
    print("Benchmark for Gemini (Manual Mode) Complete!")
    conn.close()

if __name__ == "__main__":
    run_manual_gemini()
