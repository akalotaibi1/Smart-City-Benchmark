"""
analysis/visualizations.py
Generates the plots required for the IEEE phase 4 paper.
"""

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_results.db")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM results", conn)
    conn.close()
    return df

def generate_plots():
    if not os.path.exists(DB_PATH):
        print(f"Skipping plots: DB {DB_PATH} not found.")
        return
        
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_data()
    if len(df) == 0:
        print("DB is empty. Run benchmark first.")
        return
        
    # Aggregate medians
    grouped = df.groupby(["query_id", "domain", "model"])[["bleu", "rouge_l", "human_score", "latency_ms", "cost_usd", "peak_ram_mb"]].median().reset_index()
    summary = grouped.groupby("model")[["bleu", "rouge_l", "human_score", "latency_ms", "cost_usd", "peak_ram_mb"]].mean().reset_index()

    # 1. Bar Chart: Quality Scores by Model
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary, x='model', y='human_score', palette='viridis')
    plt.title('Average Human Rubric Score by Model')
    plt.ylabel('Score (1-5)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'quality_bar.png'))
    plt.close()

    # 2. Box Plot: Latency variance
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=grouped, x='model', y='latency_ms', palette='Set2')
    plt.title('Latency Distribution (ms) by Model')
    plt.yscale('log')
    plt.ylabel('Latency (ms, log scale)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'latency_box.png'))
    plt.close()

    # 3. Pareto Frontier: Cost vs Quality
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=summary, x='cost_usd', y='human_score', hue='model', s=200)
    plt.title('Pareto Frontier: Cost vs. Quality')
    plt.xlabel('Average Cost (USD)')
    plt.ylabel('Average Human Score (1-5)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'pareto_frontier.png'))
    plt.close()

    # 4. Radar Chart
    # Plotly makes radar charts very well
    categories = ['BLEU (Scaled)', 'ROUGE-L (Scaled)', 'Human Score (Scaled)', 'Inverse Latency', 'Inverse Cost']
    
    # Simple max scaling for visualization clarity
    fig = go.Figure()
    
    for model in summary['model']:
        row = summary[summary['model'] == model].iloc[0]
        
        # Safe inverse handling
        inv_lat = 1000 / row['latency_ms'] if row['latency_ms'] > 0 else 0
        inv_cost = 0.001 / row['cost_usd'] if row['cost_usd'] > 0 else 1
        
        val = [
            row['bleu'] * 5,          # scale 0-1 to 0-5
            row['rouge_l'] * 5,       # scale 0-1 to 0-5
            row['human_score'],           # naturally 1-5
            min(inv_lat, 5),          # Cap inverses
            min(inv_cost, 5)          # Cap inverses
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=val,
            theta=categories,
            fill='toself',
            name=model
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
        showlegend=True,
        title="Model Trade-off Radar Chart"
    )
    
    # Save as HTML and static image (req kaleidoscope)
    fig.write_html(os.path.join(FIG_DIR, 'radar_chart.html'))
    # try:
    #     fig.write_image(os.path.join(FIG_DIR, 'radar_chart.png'))
    # except Exception as e:
    #     print("Note: Could not save static PNG radar chart. Requires 'kaleido' package.")
    #     print(e)
        
    # 5. Domain-Specific Quality Heatmap
    domain_summary = grouped.groupby(["model", "domain"])["human_score"].mean().unstack()
    plt.figure(figsize=(10, 6))
    sns.heatmap(domain_summary, annot=True, cmap='YlGnBu', fmt=".2f", linewidths=.5)
    plt.title('Average Human Score by Domain and Model')
    plt.ylabel('Model')
    plt.xlabel('Smart City Domain')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'domain_heatmap.png'))
    plt.close()

    # 6. Distribution of Human Scores (Violin Plot)
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=grouped, x='model', y='human_score', palette='muted', inner='quartile')
    plt.title('Distribution and Consistency of Human Scores')
    plt.ylabel('Score (1-5)')
    plt.xlabel('Model')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'score_violin.png'))
    plt.close()

    # 7. Token Generation Efficiency (Scatter)
    df_tokens = df[df['tokens_per_sec'] > 0] # Filter out failures
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_tokens, x='tokens_per_sec', y='latency_ms', hue='model', alpha=0.6)
    plt.title('Token Efficiency: Generation Speed vs. Total Latency')
    plt.xlabel('Throughput (Tokens Per Second)')
    plt.ylabel('Latency (ms)')
    plt.yscale('log')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'token_efficiency.png'))
    plt.close()

    print(f"Generated {len(os.listdir(FIG_DIR))} figure files in {FIG_DIR}")

if __name__ == "__main__":
    generate_plots()
