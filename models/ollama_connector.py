"""
models/ollama_connector.py
Generic Ollama connector for all 3 local SLMs.
Works both locally (localhost:11434) and via Colab tunnel (set OLLAMA_BASE_URL).

Models supported:
  phi3:mini
  mistral:7b-instruct-q4_0
  tinyllama
"""
import os
import json
import requests
import time
from dotenv import load_dotenv
from backend.prompt_templates import SYSTEM_PROMPT

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GENERATE_URL    = f"{OLLAMA_BASE_URL}/api/generate"
TIMEOUT         = 300  # seconds – local models are slow on CPU


def query(model_id: str, prompt: str) -> tuple[str, int, int]:
    """
    Calls the Ollama generate API for the given model.
    Returns (response_text, tokens_in, tokens_out).

    Run Ollama on Colab:
        !curl -fsSL https://ollama.com/install.sh | sh
        !ollama serve &
        !ollama pull phi3:mini
    """
    full_prompt = f"[SYSTEM]{SYSTEM_PROMPT}\n\n[USER]{prompt}\n\n[ASSISTANT]"

    payload = {
        "model":  model_id,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        },
    }

    try:
        resp = requests.post(GENERATE_URL, json=payload, timeout=TIMEOUT)
        resp.raise_for_status()
        data     = resp.json()
        text     = data.get("response", "").strip()
        tok_in   = data.get("prompt_eval_count", 0)
        tok_out  = data.get("eval_count", 0)
        return text, tok_in, tok_out
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            "Start Ollama with: ollama serve"
        )


# ── Convenience wrappers so each model has its own module interface ────────

def query_phi3(prompt: str)    -> tuple[str, int, int]:
    return query("phi3:mini", prompt)

def query_mistral(prompt: str) -> tuple[str, int, int]:
    return query("mistral:7b-instruct-q4_0", prompt)

def query_tinyllama(prompt: str) -> tuple[str, int, int]:
    return query("tinyllama", prompt)


def check_ollama_health() -> bool:
    """Returns True if Ollama server is reachable."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


if __name__ == "__main__":
    if check_ollama_health():
        print("✅ Ollama is running at", OLLAMA_BASE_URL)
        models_resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags").json()
        pulled = [m["name"] for m in models_resp.get("models", [])]
        print("Pulled models:", pulled)
    else:
        print("❌ Ollama not reachable at", OLLAMA_BASE_URL)
