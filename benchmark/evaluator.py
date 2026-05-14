"""
benchmark/evaluator.py
Evaluation module that computes automated metrics (BLEU, ROUGE)
and uses Gemini as an LLM-as-Judge to score the response against a rubric.
"""

import json
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import models.gemini_connector as gemini
from backend.router import MODELS
from backend.prompt_templates import build_judge_prompt

# Ensure NLTK punkt is available (can just use simple split for basic evaluation if unavail)
# nltk.download('punkt')

def compute_bleu(response: str, reference: str) -> float:
    """Computes BLEU score between response and reference."""
    if not response or not reference:
        return 0.0
    
    # Simple tokenization
    ref_tokens = [reference.lower().split()]
    resp_tokens = response.lower().split()
    
    smoothie = SmoothingFunction().method1
    score = sentence_bleu(ref_tokens, resp_tokens, smoothing_function=smoothie)
    return round(score, 4)

def compute_rouge(response: str, reference: str) -> float:
    """Computes ROUGE-L fmeasure between response and reference."""
    if not response or not reference:
        return 0.0
        
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference, response)
    return round(scores['rougeL'].fmeasure, 4)

def human_rubric_score(query: str, ground_truth: str, response: str) -> dict:
    """
    Uses Gemini as an LLM-as-Judge to score the response.
    Returns a dictionary of scores. e.g. {"factual_accuracy": 5, "relevance": 5, ...}
    If Gemini fails or format is bad, returns zeros.
    """
    if not response:
        return {"factual_accuracy": 0, "relevance": 0, "clarity": 0, "completeness": 0}
        
    prompt = build_judge_prompt(query, ground_truth, response)
    
    # Use any model from the registry (now allows Groq or others to be the judge)
    judge_model_name = os.getenv("JUDGE_MODEL", "models/gemini-2.5-flash")
    
    try:
        # Call the selected judge's connector directly
        connector_fn, _ = MODELS.get(judge_model_name, MODELS["models/gemini-2.5-flash"])
        judge_resp, _, _ = connector_fn(prompt)
        
        # Clean response to ensure it's just JSON
        text = judge_resp.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
            
        data = json.loads(text.strip())
        
        return {
            "factual_accuracy": float(data.get("factual_accuracy", 0)),
            "relevance": float(data.get("relevance", 0)),
            "clarity": float(data.get("clarity", 0)),
            "completeness": float(data.get("completeness", 0)),
        }
    except Exception as e:
        print(f"  [Evaluator Warning] LLM-as-Judge parse failed: {e}")
        return {"factual_accuracy": 0, "relevance": 0, "clarity": 0, "completeness": 0}

def evaluate_response(query: str, ground_truth: str, response: str) -> dict:
    """Runs all metrics on a single response."""
    bleu = compute_bleu(response, ground_truth)
    rouge = compute_rouge(response, ground_truth)
    rubric = human_rubric_score(query, ground_truth, response)
    
    # We will compute a single 'human_score' average from the rubric, 
    # to store easily in the SQLite DB, but we could also store individual parts.
    avg_human_score = sum(rubric.values()) / max(len(rubric), 1)
    
    return {
        "bleu": bleu,
        "rouge_l": rouge,
        "human_score": round(avg_human_score, 2),
        "rubric_details": rubric
    }
