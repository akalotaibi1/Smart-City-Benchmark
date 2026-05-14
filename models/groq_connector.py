"""
models/groq_connector.py
Groq API connector – Llama-3-70B (free tier).
"""
import os
import time
from groq import Groq
from dotenv import load_dotenv
from backend.prompt_templates import SYSTEM_PROMPT, build_user_prompt

load_dotenv()

MODEL_ID = "llama-3.3-70b-versatile"
_client  = Groq(api_key=os.environ["GROQ_API_KEY"])

# Groq free tier: ~30 RPM, be conservative
_MIN_GAP_S = 2.1
_last_call  = 0.0


def query(prompt: str, model_id: str = MODEL_ID, max_retries: int = 4) -> tuple[str, int, int]:
    """Returns (response_text, tokens_in, tokens_out)."""
    global _last_call
    elapsed = time.time() - _last_call
    if elapsed < _MIN_GAP_S:
        time.sleep(_MIN_GAP_S - elapsed)

    for attempt in range(max_retries):
        try:
            completion = _client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.1,
                max_tokens=512,
            )
            _last_call = time.time()
            text    = completion.choices[0].message.content or ""
            tok_in  = completion.usage.prompt_tokens or 0
            tok_out = completion.usage.completion_tokens or 0
            return text, tok_in, tok_out
        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "rate" in error_str or "503" in error_str or "capacity" in error_str:
                wait = (2 ** attempt) * 5  # Increased base wait to 5s
                print(f"  [Groq] Model busy/limit (Attempt {attempt+1}) – retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Groq failed after {max_retries} retries")


def get_model_id() -> str:
    return MODEL_ID
