import os
import json
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from scipy.stats import linregress

load_dotenv()


def build_anomaly_summary(
    node_name,
    time,
    measured,
    predicted,
    residual,
    flags,
):
    """
    Converts time-series and anomaly detection artifacts into a structured anomaly summary.
    """
    time = np.asarray(time)
    measured = np.asarray(measured)
    predicted = np.asarray(predicted)
    residual = np.asarray(residual)
    flags = np.asarray(flags).astype(bool)

    out = {
        "node": node_name,
        "is_anomaly": bool(np.any(flags)),
    }

    if np.any(flags):
        anomaly_indices = np.where(flags)[0]
        first_idx = anomaly_indices[0]
        last_idx = anomaly_indices[-1]
        anomaly_times = time[anomaly_indices]

        out["first_anomaly_time"] = float(time[first_idx])
        out["last_anomaly_time"] = float(time[last_idx])
        out["anomaly_duration"] = float(anomaly_times[-1] - anomaly_times[0])
        out["max_abs_residual"] = float(np.max(np.abs(residual[anomaly_indices])))
        out["mean_residual_after_onset"] = float(np.mean(residual[first_idx:]))
        out["mean_abs_residual_after_onset"] = float(np.mean(np.abs(residual[first_idx:])))

        if len(time[first_idx:]) >= 2:
            slope = linregress(time[first_idx:], residual[first_idx:]).slope
        else:
            slope = 0.0
        out["residual_trend"] = float(slope)

        pre_anomaly_resid = residual[:first_idx] if first_idx > 0 else np.array([0.0])
        anomaly_resid = residual[anomaly_indices]

        out["severity_delta_abs_residual"] = float(
            np.mean(np.abs(anomaly_resid)) - np.mean(np.abs(pre_anomaly_resid))
        )

        out["predicted_at_onset"] = float(predicted[first_idx])
        out["measured_at_onset"] = float(measured[first_idx])

    else:
        out["first_anomaly_time"] = None
        out["last_anomaly_time"] = None
        out["anomaly_duration"] = 0.0
        out["max_abs_residual"] = float(np.max(np.abs(residual)))
        out["mean_residual_after_onset"] = float(np.mean(residual))
        out["mean_abs_residual_after_onset"] = float(np.mean(np.abs(residual)))
        out["residual_trend"] = 0.0
        out["severity_delta_abs_residual"] = 0.0
        out["predicted_at_onset"] = None
        out["measured_at_onset"] = None

    return out


def get_llm(model="gpt-4o-mini", temperature=0.2):
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not set")

    return ChatOpenAI(
        model=model,
        temperature=temperature,
    )


def build_llm_prompt(summary: dict) -> str:
    summary_json = json.dumps(summary, indent=2)

    return f"""
Structured anomaly summary:
{summary_json}

Provide:

1. Likely anomaly type
2. Engineering explanation
3. Supporting evidence from the summary
4. Recommended next diagnostic step
5. Operator-friendly summary (2-3 sentences)

Only use provided data. Do not invent facts.
""".strip()


def generate_anomaly_report(summary: dict):
    llm = get_llm()

    system = SystemMessage(
        content=(
            "You are an engineering monitoring assistant for a hybrid digital twin "
            "of a thermal system. Provide concise, practical, engineering-focused explanations."
        )
    )

    human = HumanMessage(content=build_llm_prompt(summary))

    response = llm.invoke([system, human])
    return response.content


def save_report_markdown(report_text: str, filepath: str):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text, encoding="utf-8")