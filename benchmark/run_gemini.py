import sys
import os
import json
import time
import random

# Add parent directory to path to import backend/models
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.base_runner import setup_db, is_already_run, save_result, DATASET_PATH, RUNS_PER_MODEL
from backend.router import run_query
from benchmark.evaluator import evaluate_response
import models.gemini_connector as gemini

MODEL_NAME = "models/gemini-3.1-flash-lite-preview"
TOTAL_REQUEST_LIMIT = 497

def run_automated_gemini():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}.")
        return

    with open(DATASET_PATH, 'r') as f:
        dataset = json.load(f)

    conn = setup_db()
    total_planned = len(dataset) * RUNS_PER_MODEL
    
    print("=== Gemini Automated 'Slow-Burn' Runner ===")
    print(f"Target Model: {MODEL_NAME}")
    print(f"Limits: 5-10s Jitter | Max {TOTAL_REQUEST_LIMIT} Total Attempts (incl. retries)")
    print("="*50)

    runs_completed = 0

    for item in dataset:
        if gemini.TOTAL_REQUESTS_IN_SESSION >= TOTAL_REQUEST_LIMIT:
            break

        for run_num in range(1, RUNS_PER_MODEL + 1):
            if gemini.TOTAL_REQUESTS_IN_SESSION >= TOTAL_REQUEST_LIMIT:
                break
            
            # 1. Skip if already in DB
            if is_already_run(conn, item["id"], MODEL_NAME, run_num):
                continue
            
            # 2. Random Gap (5-10 seconds)
            jitter = random.uniform(5.0, 10.0)
            print(f"\n  [Counter: {gemini.TOTAL_REQUESTS_IN_SESSION}/{TOTAL_REQUEST_LIMIT}] Waiting {jitter:.1f}s jitter...")
            time.sleep(jitter)

            print(f"  Running {item['id']} (Run {run_num})...")
            
            # 3. Execute Query
            # This call might internal-retry multiple times. 
            # Each retry increment gemini.TOTAL_REQUESTS_IN_SESSION automatically.
            snapshot_obj = run_query(MODEL_NAME, item['query'], query_id=item['id'], run_num=run_num)
            snapshot = snapshot_obj.to_dict()
            
            # 4. Handle Results
            if snapshot.get("error"):
                print(f"    ⚠ Attempt failed: {snapshot['error']}")
                # We do NOT save on error, per your previous success-only requirement
            else:
                # 5. Evaluate (Runs on Groq/Llama-3.1-8B, doesn't count toward Gemini limit)
                eval_scores = evaluate_response(item["query"], item["ground_truth"], snapshot["response"])
                
                # 6. Save
                save_result(conn, item, MODEL_NAME, run_num, snapshot, eval_scores)
                print(f"    ✅ Success. Human Score: {eval_scores['human_score']}")

    print("\n" + "="*50)
    if gemini.TOTAL_REQUESTS_IN_SESSION >= TOTAL_REQUEST_LIMIT:
        print(f"STOPPED: Reached session limit of {TOTAL_REQUEST_LIMIT} requests.")
        print("Please resume tomorrow or with a different key.")
    else:
        print(f"Benchmark for {MODEL_NAME} Complete!")
    
    conn.close()

if __name__ == "__main__":
    run_automated_gemini()
