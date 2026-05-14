"""
analysis/statistical_tests.py
Reads the benchmark results from SQLite and computes summary statistics,
paired t-tests, and confidence intervals to answer the research questions.
"""

import sqlite3
import pandas as pd
import numpy as np
from scipy import stats
import os
import json

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_results.db")

def load_data():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database not found at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM results", conn)
    conn.close()
    return df

def analyze_results():
    if not os.path.exists(DB_PATH):
        print(f"Skipping stats: DB {DB_PATH} not found.")
        return

    df = load_data()
    
    # 1. Aggregate results by (query_id, model), taking the MEDIAN across runs (to reduce outlier impact)
    grouped = df.groupby(["query_id", "domain", "model"])[["bleu", "rouge_l", "human_score", "latency_ms", "cost_usd", "peak_ram_mb"]].median().reset_index()

    # 2. Overall Model Summaries (Mean of medians across all queries)
    summary = grouped.groupby("model")[["bleu", "rouge_l", "human_score", "latency_ms", "cost_usd", "peak_ram_mb"]].mean().reset_index()
    print("\n--- Overall Model Summaries (Mean of cross-run Medians) ---")
    print(summary.to_string(index=False))

    # Save summary to CSV for paper
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    summary.to_csv(os.path.join(out_dir, "overall_summary.csv"), index=False)
    
    # 3. Statistical Testing: Is the best SLM statistically less accurate than the best LLM?
    print("\n--- Paired T-Tests (Confidence Intervals) ---")
    
    # For this example, let's compare 'phi3-mini-local' to 'models/gemini-3.1-flash-lite-preview'
    try:
        phi3_scores = grouped[grouped['model'] == 'phi3-mini-local'].sort_values('query_id')['human_score'].values
        gemini_scores = grouped[grouped['model'] == 'models/gemini-3.1-flash-lite-preview'].sort_values('query_id')['human_score'].values
        
        if len(phi3_scores) > 0 and len(phi3_scores) == len(gemini_scores):
            t_stat, p_val = stats.ttest_rel(gemini_scores, phi3_scores)
            mean_diff = np.mean(gemini_scores) - np.mean(phi3_scores)
            
            # 95% CI for the difference
            ci = stats.t.interval(0.95, len(gemini_scores)-1, loc=mean_diff, scale=stats.sem(gemini_scores - phi3_scores))
            
            print(f"Gemini 3.1 Flash Lite vs Phi-3 Human Score Diff: {mean_diff:.3f}")
            print(f"p-value: {p_val:.4e}")
            print(f"95% CI of Difference: ({ci[0]:.3f}, {ci[1]:.3f})")
            
            if p_val < 0.05:
                print("Result: Statistically significant difference.")
            else:
                print("Result: NO statistically significant difference.")
    except Exception as e:
        print("Not enough data to run t-tests yet.")

if __name__ == "__main__":
    analyze_results()
