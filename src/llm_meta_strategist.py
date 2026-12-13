"""Optional 4-bit threshold selection for six external battery cohorts."""

from __future__ import annotations

import sys

if "src.hw_guard" in sys.modules:
    sys.modules.setdefault("hw_guard", sys.modules["src.hw_guard"])
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard
    sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)

import gc
import json
import re
from typing import Dict, Tuple

import numpy as np


def summarize_unlabeled_cohort_fingerprint(X_tab_cp10: np.ndarray) -> Dict[str, float]:
    """Compute strictly unlabeled 10-cycle cohort diagnostics (zero EOL/SOH label exposure)."""
    # Indices match src/features.py:
    # 5=cum_fade, 8=slope_all, 18=reb_max, 20=noise_ratio, 39=vdl2_end, 44=mt_rate
    return {
        "n_cells": int(len(X_tab_cp10)),
        "median_cum_fade_cp10": round(float(np.median(X_tab_cp10[:, 5])), 5),
        "iqr_cum_fade_cp10": round(float(np.percentile(X_tab_cp10[:, 5], 75) - np.percentile(X_tab_cp10[:, 5], 25)), 5),
        "median_rebound_cp10": round(float(np.median(X_tab_cp10[:, 18])), 5),
        "frac_high_rebound_gt1pp": round(float(np.mean(X_tab_cp10[:, 18] > 0.01)), 4),
        "median_noise_ratio": round(float(np.median(X_tab_cp10[:, 20])), 4),
        "median_curve_drift_l2": round(float(np.median(X_tab_cp10[:, 39])), 5),
        "temp_sensor_valid_rate": round(float(np.mean(X_tab_cp10[:, 44])), 4),
    }


def recommend_thresholds_batch_local_4bit_llm(
    X_tab_cp10_by_lab: Dict[str, np.ndarray],
    thresholds_grid: Tuple[float, ...] = (0.14, 0.20, 0.26, 0.32, 0.38, 0.45, 0.55, 0.70, 0.90),
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    default_thr: float = 0.38,
    fail_on_error: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Load local 4-bit Qwen2.5-7B ONCE with explicit fp16 + low_cpu_mem_usage + hw_guard telemetry."""
    fps = {lab: summarize_unlabeled_cohort_fingerprint(arr) for lab, arr in X_tab_cp10_by_lab.items()}
    out: Dict[str, Dict[str, object]] = {}
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for 4-bit LLM quantization.")

        hw_guard.GLOBAL_HW_GUARD.check("llm_pre_load")
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=qcfg,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        peak_stats = hw_guard.GLOBAL_HW_GUARD.check("llm_after_load")
        grid_str = ", ".join(f"{t:.2f}" for t in thresholds_grid)

        for lab, fp in fps.items():
            prompt = (
                "You are a quantitative battery testing budget strategist. Given ONLY unlabeled first-10-cycle "
                "statistical diagnostics of a newly arriving battery cohort, select a stopping uncertainty threshold "
                f"`threshold` from [{grid_str}]. Larger threshold (0.45-0.70) stops earlier (~10-20 cycles) when early "
                "capacity fade dispersion is clean and rebound/noise is low; smaller threshold (0.14-0.32) tests longer "
                "(30-70 cycles) when early rebound/noise is high or fade signal is flat.\n"
                f"Unlabeled Cohort Fingerprint: {json.dumps(fp)}\n"
                'Respond strictly with JSON: {"threshold": <float from list>, "reason": "<short>"}'
            )
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok([text], return_tensors="pt").to(mdl.device)
            with torch.no_grad():
                gen = mdl.generate(**inputs, max_new_tokens=96, do_sample=False)
            reply = tok.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            m = re.search(r'"threshold"\s*:\s*([0-9]+(?:\.[0-9]+)?)', reply)
            if not m:
                raise ValueError(f"No threshold found in Qwen reply for {lab}")
            raw_thr = float(m.group(1))
            snapped = float(min(thresholds_grid, key=lambda g: abs(g - raw_thr)))
            out[lab] = {
                "mode": "local_4bit_llm",
                "model_id": model_id,
                "fingerprint": fp,
                "raw_reply": reply[:240],
                "raw_threshold": round(raw_thr, 4),
                "snapped_threshold": snapped,
                "llm_load_telemetry": peak_stats,
            }

        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()
        return out
    except Exception as exc:
        if fail_on_error:
            raise
        err_msg = str(exc)[:220]
        for lab, fp in fps.items():
            out[lab] = {
                "mode": "fallback_default",
                "reason": err_msg,
                "fingerprint": fp,
                "raw_threshold": default_thr,
                "snapped_threshold": default_thr,
            }
        return out


def ablation_inputs(workspace, live_results=None):
    """Keep threshold choice and GPU measurement traceable to the same run."""
    if live_results is None:
        path = workspace / "manifests" / "qwen_reference.json"
        ref = json.loads(path.read_text(encoding="utf-8"))
        recs = ref["per_lab_recommendations"]
        peak = ref["device_peak_mib"]
        source = "archived"
    else:
        section = live_results.get("llm_meta_ablation") or {}
        recs = section.get("per_lab_recommendations", {})
        peak = live_results["hw_guard"]["peak_gpu_used_mb"]
        source = "live"
    from src.activebatt_config import EXTERNAL_LABS
    if set(recs) != set(EXTERNAL_LABS) or any(
        row.get("mode") != "local_4bit_llm" for row in recs.values()
    ):
        raise ValueError("Six real Qwen outputs required. Run step3 with --run-llm-ablation.")
    return {"source": source, "device_peak_mib": peak,
            "thresholds": {lab: row["snapped_threshold"] for lab, row in recs.items()}}
