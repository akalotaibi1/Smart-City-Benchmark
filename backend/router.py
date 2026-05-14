"""
backend/router.py
Central dispatcher: given a model name and query,
calls the correct connector and wraps everything in instrumentation.
Returns a MetricSnapshot.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.instrumentation  import Instrumentation
from backend.prompt_templates import build_user_prompt
import models.gemini_connector   as gemini
import models.groq_connector     as groq
import models.ollama_connector   as ollama

# Registry: display name → (connector_fn, model_id_for_cost_table)
MODELS = {
    "models/gemini-2.5-flash":           (lambda p: gemini.query(p),         "models/gemini-2.5-flash"),
    "models/gemini-3.1-flash-lite-preview": (lambda p: gemini.query(p),      "models/gemini-3.1-flash-lite-preview"),
    "llama-3.3-70b-groq":                (lambda p: groq.query(p),           "llama-3.3-70b-versatile"),
    "phi3-mini-local":           (lambda p: ollama.query_phi3(p),    "phi3:mini"),
    "mistral-7b-local":          (lambda p: ollama.query_mistral(p), "mistral:7b-instruct-q4_0"),
    "tinyllama-local":           (lambda p: ollama.query_tinyllama(p),"tinyllama"),
    "llama-3-1-8b-instant-groq": (lambda p: groq.query(p, model_id="llama-3.1-8b-instant"), "llama-3.1-8b-instant"),
}

ALL_MODEL_NAMES = list(MODELS.keys())


def run_query(model_name: str, query_text: str,
              query_id: str = "unknown", run_num: int = 1):
    """
    Dispatch one query to one model.
    Returns a MetricSnapshot (or a snapshot with error flag on failure).
    """
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {ALL_MODEL_NAMES}")

    connector_fn, cost_model_id = MODELS[model_name]
    prompt = build_user_prompt(query_text)

    with Instrumentation(cost_model_id, query_id, run_num) as instr:
        try:
            response, tok_in, tok_out = connector_fn(prompt)
            error = None
        except Exception as e:
            response, tok_in, tok_out = "", 0, 0
            error = str(e)
            print(f"  ⚠  [{model_name}] Error on {query_id}: {e}")

    return instr.finalize(response, tok_in, tok_out, error=error)
