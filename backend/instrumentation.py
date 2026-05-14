"""
backend/instrumentation.py
Wraps any model call with timing, token counting, memory monitoring,
and cost estimation. Returns a unified MetricSnapshot dataclass.
"""
import time
import psutil
import os
from dataclasses import dataclass, asdict
from typing import Optional

# ── Cost table (USD per 1M tokens) ────────────────────────────────────────
COST_TABLE = {
    "models/gemini-2.5-flash": {"input": 0.10,  "output": 0.40},
    "models/gemini-3.1-flash-lite-preview": {"input": 0.05,  "output": 0.20},  # Lite models are cheaper
    "llama-3.3-70b-versatile": {"input": 0.00,   "output": 0.00},   # Groq free tier
    "phi3:mini":        {"input": 0.00,   "output": 0.00},   # local electricity
    "mistral:7b-instruct-q4_0": {"input": 0.00, "output": 0.00},
    "tinyllama":        {"input": 0.00,   "output": 0.00},
}

# Electricity rate (USD / kWh) and device TDP (W) for local models
ELECTRICITY_RATE = float(os.getenv("ELECTRICITY_RATE_USD_KWH", "0.12"))
LOCAL_DEVICE_TDP_W = {
    "phi3:mini":                 8.0,   # CPU-mode RPi5 equivalent
    "mistral:7b-instruct-q4_0": 12.0,
    "tinyllama":                 6.0,
}


@dataclass
class MetricSnapshot:
    model:          str
    query_id:       str
    run_num:        int
    response:       str
    latency_ms:     float
    tokens_in:      int
    tokens_out:     int
    tokens_per_sec: float
    peak_ram_mb:    float
    cost_usd:       float
    error:          Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class Instrumentation:
    """
    Context manager that measures latency and RAM delta around a model call.

    Usage:
        with Instrumentation("gemini-1.5-flash", "Q001", 1) as instr:
            response, tokens_in, tokens_out = call_model(...)
        snapshot = instr.finalize(response, tokens_in, tokens_out)
    """

    def __init__(self, model: str, query_id: str, run_num: int):
        self.model    = model
        self.query_id = query_id
        self.run_num  = run_num
        self._proc    = psutil.Process(os.getpid())
        self._ram_before = 0.0
        self._start      = 0.0

    def __enter__(self):
        self._ram_before = self._proc.memory_info().rss / 1024 / 1024  # MB
        self._start      = time.perf_counter()
        return self

    def __exit__(self, *args):
        self._elapsed_s  = time.perf_counter() - self._start
        self._ram_after  = self._proc.memory_info().rss / 1024 / 1024

    def finalize(
        self,
        response: str,
        tokens_in: int,
        tokens_out: int,
        error: Optional[str] = None,
    ) -> MetricSnapshot:
        latency_ms    = self._elapsed_s * 1000
        peak_ram_mb   = max(self._ram_after - self._ram_before, 0.0)
        tok_per_sec   = (tokens_out / self._elapsed_s) if self._elapsed_s > 0 else 0.0

        # Cost calculation
        cost = self._compute_cost(tokens_in, tokens_out)

        return MetricSnapshot(
            model          = self.model,
            query_id       = self.query_id,
            run_num        = self.run_num,
            response       = response,
            latency_ms     = round(latency_ms, 2),
            tokens_in      = tokens_in,
            tokens_out     = tokens_out,
            tokens_per_sec = round(tok_per_sec, 2),
            peak_ram_mb    = round(peak_ram_mb, 2),
            cost_usd       = round(cost, 8),
            error          = error,
        )

    def _compute_cost(self, tokens_in: int, tokens_out: int) -> float:
        rates = COST_TABLE.get(self.model)
        if not rates:
            return 0.0

        if rates["input"] > 0 or rates["output"] > 0:
            # Cloud API pricing
            return (tokens_in * rates["input"] + tokens_out * rates["output"]) / 1_000_000

        # Local model – estimate from electricity
        tdp = LOCAL_DEVICE_TDP_W.get(self.model, 10.0)
        hours = self._elapsed_s / 3600
        kwh   = tdp * hours / 1000
        return kwh * ELECTRICITY_RATE
