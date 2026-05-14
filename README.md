# Smart City AI Benchmark 🏙️🤖

An automated evaluation framework to benchmark Large Language Models (LLMs) and Small Language Models (SLMs) for use in Smart City Conversational Assistants. 

This project evaluates cloud-based models (Gemini, Llama) against edge-deployed SLMs (Mistral, Phi-3, TinyLlama) across domains like Public Transit, Weather Emergencies, Civic Services, and City Events. It was developed to generate data for academic and technical research papers.

## Features
*   **Dual-Metric Evaluation**: Uses both lexical metrics (BLEU, ROUGE-L) and an independent LLM-as-a-Judge (Kimi K2 via Groq) to evaluate semantic clarity and factual accuracy.
*   **Instrumentation**: Tracks end-to-end latency, tokens-per-second, and API/electricity costs for each query.
*   **Robust Runners**: Features smart retry systems, rate limiting, and exponential backoff to handle free-tier API limits perfectly.
*   **Statistical Analysis**: Automatically runs Paired T-Tests and outputs graphs to validate scientific hypotheses.

## The Benchmark Data
The completed data set evaluates models on 200 distinct urban queries, executed 3 times each, resulting in 3,000 recorded instances. 

### Key Findings
1.  **Highest Quality**: Gemini 3.1 Flash Lite scored highest on completeness and human rubric metrics (3.96/5).
2.  **Lowest Latency**: Llama-3.3-70B executed on Groq generated complex reasoning in an average of just 2.5 seconds.
3.  **Edge Trade-offs**: Local SLMs like Mistral-7B provide data privacy but suffer from >14 second latency on basic hardware, making them less suitable for real-time voice interfaces.

## Usage

**1. Set up Environment**
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure API Keys**
Update the `.env` file with your `GEMINI_API_KEY` and `GROQ_API_KEY`.

**3. Run Benchmarks**
Use the custom runners to populate the SQLite database:
```bash
python benchmark/run_gemini.py
python benchmark/run_groq.py
python benchmark/run_mistral.py  # Requires local Ollama
```

**4. Generate Results**
Run the analysis scripts to generate the `.csv` summaries and the `.png` visualizations:
```bash
python analysis/statistical_tests.py
python analysis/visualizations.py
```

## Authors & Resources
*   **Dataset**: 200 Unique Smart City operations queries.
*   **Judging Model**: Kimi K2 Instruct via Groq.
*   **Final Output**: Contains the LaTeX files (`paper/ieee_paper.tex`) for technical publication.
