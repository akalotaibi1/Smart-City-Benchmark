import os
import time
import random
from google import genai
from google.genai import types
from dotenv import load_dotenv
from backend.prompt_templates import SYSTEM_PROMPT

load_dotenv()

# Stable high-throughput model for research
MODEL_ID = "models/gemini-3.1-flash-lite-preview"

# Global client that can be refreshed
client = None

def refresh_client(api_key: str):
    """Updates the global GenAI client with a new API key using the Global V1Alpha endpoint."""
    global client
    # Using 'v1alpha' triggers the more advanced global routing system
    client = genai.Client(
        api_key=api_key,
        http_options={'api_version': 'v1alpha'}
    )

# Initialize with env key by default
if "GEMINI_API_KEY" in os.environ:
    refresh_client(os.environ["GEMINI_API_KEY"])

# Standard 15 RPM for Flash Lite: 4.1s
_MIN_GAP_S = 4.1
_last_call  = 0.0

# Global counter to track every single attempt (including retries) for quota management
TOTAL_REQUESTS_IN_SESSION = 0

def query(prompt: str, max_retries: int = 10) -> tuple[str, int, int]:
    """
    Returns (response_text, tokens_in, tokens_out).
    Implements aggressive exponential backoff and absolute request counting.
    """
    global _last_call, TOTAL_REQUESTS_IN_SESSION
    
    # 1.0 to 3.0 seconds jitter
    jitter = random.uniform(1.0, 3.0)
    
    elapsed = time.time() - _last_call
    wait_needed = (_MIN_GAP_S + jitter) - elapsed
    if wait_needed > 0:
        time.sleep(wait_needed)

    for attempt in range(max_retries):
        TOTAL_REQUESTS_IN_SESSION += 1
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                    max_output_tokens=512,
                )
            )
            _last_call = time.time()
            
            try:
                text = response.text or ""
                tok_in = response.usage_metadata.prompt_token_count or 0
                tok_out = response.usage_metadata.candidates_token_count or 0
                return text, tok_in, tok_out
            except Exception:
                return "Error: Empty or blocked response from Gemini.", 0, 0
            
        except Exception as e:
            error_str = str(e).lower()
            
            # Check for Daily Quota exhaustion (1,500 total)
            if "quota" in error_str and ("exhausted" in error_str or "limit" in error_str):
                print("  [Gemini CRITICAL] Daily Quota Exhausted. Stopping Benchmark.")
                raise RuntimeError("API_QUOTA_EXHAUSTED") from e

            # Handle Rate Limit (429) or Service Unavailable (503 / High Demand)
            if any(x in error_str for x in ["429", "503", "limit", "demand", "unavailable"]):
                # Increase wait time: 30s, 60s, 120s...
                wait = (2 ** attempt) * 30 
                # Cap max wait at 10 minutes
                wait = min(wait, 600)
                
                print(f"  [Gemini] { 'High Demand' if '503' in error_str else 'Rate Limit' } (Attempt {attempt+1}/{max_retries}) – retrying in {wait}s ...")
                time.sleep(wait)
            else:
                raise
                
    # If we reach here, we've failed all retries. 
    # Mandatory 10-minute COOL DOWN before returning to the benchmark loop 
    # to let the service/quota breathe.
    print("  [Gemini] ALL RETRIES FAILED. Cooling down for 10 minutes before next run...")
    time.sleep(600)
    raise RuntimeError(f"Gemini failed after {max_retries} attempts. Cooling down performed.")

def get_model_id() -> str:
    return MODEL_ID
