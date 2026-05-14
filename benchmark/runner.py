"""
benchmark/runner.py
Runs the benchmark across all models and queries, storing results in SQLite.
"""

import sys
import os
import json
import sqlite3
import time
from typing import List, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.router import run_query, ALL_MODEL_NAMES
from benchmark.evaluator import evaluate_response
from dotenv import load_dotenv

load_dotenv()

RUNS_PER_MODEL = int(os.getenv("BENCHMARK_RUNS", "3"))
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_results.db")
DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset.json")

def setup_db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id TEXT,
        domain TEXT,
        query TEXT,
        model TEXT,
        run_num INTEGER,
        response TEXT,
        ground_truth TEXT,
        bleu REAL,
        rouge_l REAL,
        human_score REAL,
        latency_ms REAL,
        cost_usd REAL,
        peak_ram_mb REAL,
        tokens_per_sec REAL,
        timestamp TEXT
    )
    ''')
    conn.commit()
    return conn

def is_already_run(conn: sqlite3.Connection, query_id: str, model: str, run_num: int) -> bool:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT 1 FROM results WHERE query_id = ? AND model = ? AND run_num = ?",
        (query_id, model, run_num)
    )
    return cursor.fetchone() is not None

def save_result(conn: sqlite3.Connection, item: dict, model: str, run_num: int, snapshot: dict, eval_scores: dict):
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO results (
        query_id, domain, query, model, run_num, response, ground_truth,
        bleu, rouge_l, human_score, latency_ms, cost_usd, peak_ram_mb, tokens_per_sec, timestamp
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        item["id"],
        item["domain"],
        item["query"],
        model,
        run_num,
        snapshot["response"],
        item["ground_truth"],
        eval_scores["bleu"],
        eval_scores["rouge_l"],
        eval_scores["human_score"],
        snapshot["latency_ms"],
        snapshot["cost_usd"],
        snapshot["peak_ram_mb"],
        snapshot["tokens_per_sec"],
        time.strftime('%Y-%m-%d %H:%M:%S')
    ))
    conn.commit()

def run_benchmark():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}. Run dataset_gen.py first.")
        return

    with open(DATASET_PATH, 'r') as f:
        dataset = json.load(f)

    conn = setup_db()
    
    # We can choose explicitly which models to benchmark
    models_to_test = ALL_MODEL_NAMES
    
    total_runs = len(dataset) * len(models_to_test) * RUNS_PER_MODEL
    print(f"Starting Benchmark... Total Runs Planned: {total_runs}")

    runs_completed = 0

    for model in models_to_test:
        print(f"\nEvaluating Model: {model}")
        for item in dataset:
            for run_num in range(1, RUNS_PER_MODEL + 1):
                if is_already_run(conn, item["id"], model, run_num):
                    runs_completed += 1
                    continue
                
                print(f"  [{runs_completed+1}/{total_runs}] Running {item['id']} ({model}, Run {run_num})...")
                
                # 1. Run Query
                snapshot = run_query(model, item["query"], query_id=item["id"], run_num=run_num).to_dict()
                
                # 2. Evaluate
                if snapshot.get("error"):
                    print(f"    Error: {snapshot['error']}")
                    eval_scores = {"bleu": 0.0, "rouge_l": 0.0, "human_score": 0.0}
                else:
                    eval_scores = evaluate_response(item["query"], item["ground_truth"], snapshot["response"])
                
                # 3. Save
                save_result(conn, item, model, run_num, snapshot, eval_scores)
                runs_completed += 1

    print("\nBenchmark Complete!")
    conn.close()

if __name__ == "__main__":
    run_benchmark()
