"""
app/streamlit_app.py
Frontend UI for the Smart City benchmark.
Allows users to compare responses of different models side-by-side.
"""

import streamlit as st
import requests
import json
import os
from concurrent.futures import ThreadPoolExecutor

FASTAPI_URL = "http://localhost:8000"

st.set_page_config(layout="wide", page_title="Smart City AI Benchmark")

st.title("🏙️ Smart City AI Assistant")
st.markdown("Compare Cloud LLMs and Edge SLMs on civic queries.")

# Fetch available models
@st.cache_data(ttl=60)
def get_models():
    """Fetches models from backend but filters for the demo-specific subset."""
    # The five models requested for the demo
    DISPLAY_SUBSET = [
        "models/gemini-3.1-flash-lite-preview",
        "llama-3.3-70b-groq",
        "phi3-mini-local",
        "mistral-7b-local",
        "tinyllama-local"
    ]
    try:
        req = requests.get(f"{FASTAPI_URL}/models", timeout=2)
        all_backend_models = req.json().get("models", [])
        # Filter: only keep models that are in our DISPLAY_SUBSET
        return [m for m in all_backend_models if m in DISPLAY_SUBSET]
    except:
        # Fallback if backend is down - return the standard demo list
        return DISPLAY_SUBSET

MODELS = get_models()

# UI Layout
st.sidebar.header("Configuration")
selected_models = []
for m in MODELS:
    if st.sidebar.checkbox(m, value=(m in ["gemini-1.5-flash", "phi3-mini-local"])):
        selected_models.append(m)

query_text = st.text_area("Enter your citizen query:", "Is there any congestion on Main Street right now?")

def run_model(model_name, text):
    try:
        resp = requests.post(
            f"{FASTAPI_URL}/query",
            json={"model": model_name, "query": text, "query_id": "U1_manual"},
            timeout=300
        )
        if resp.status_code != 200:
            return {"model": model_name, "error": f"Backend error {resp.status_code}: {resp.text}"}
        return resp.json()
    except Exception as e:
        return {"model": model_name, "error": str(e)}

if st.button("Send Query", type="primary"):
    if not selected_models:
        st.warning("Please select at least one model from the sidebar.")
    elif not query_text.strip():
        st.warning("Please enter a query.")
    else:
        st.write("---")
        
        # Call all selected models in parallel
        with st.spinner(f"Running query on {len(selected_models)} models..."):
            with ThreadPoolExecutor(max_workers=len(selected_models)) as executor:
                results = list(executor.map(lambda m: run_model(m, query_text), selected_models))
        
        # Display side-by-side
        cols = st.columns(len(selected_models))
        
        for idx, col in enumerate(cols):
            res = results[idx]
            model_id = res.get("model", selected_models[idx])
            
            with col:
                st.subheader(f"🤖 {model_id}")
                
                if res.get("error"):
                    st.error(f"Error: {res['error']}")
                else:
                    st.success(res.get("response", ""))
                    
                    st.markdown(f"""
                    **Metrics:**
                    - ⏱️ **Latency:** {res.get('latency_ms', 0):.0f} ms
                    - ⚡ **Speed:** {res.get('tokens_per_sec', 0):.1f} tok/s
                    - 🧠 **RAM Δ:** {res.get('peak_ram_mb', 0):.1f} MB
                    - 💰 **Cost:** ${res.get('cost_usd', 0):.6f}
                    """)
