from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from backend.anomaly import (
    load_production_logs,
    add_anomaly_scores,
    get_top_anomalies,
    get_machine_risk_summary,
)
from backend.retriever import ProductionLogRetriever
from backend.llm import LocalLLMAssistant


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "production_logs.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. "
        "Run `python scripts/generate_sample_data.py` first."
    )

app = FastAPI(
    title="Predictive Maintenance AI Chatbot API",
    description=(
        "AI chatbot API for production log analytics, anomaly detection, "
        "retrieval-augmented context, and maintenance decision support."
    ),
    version="1.0.0",
)

raw_df = load_production_logs(str(DATA_PATH))
scored_df = add_anomaly_scores(raw_df)
retriever = ProductionLogRetriever(scored_df)
assistant = LocalLLMAssistant(model_name="llama3.2")


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/")
def root():
    return {
        "message": "Predictive Maintenance AI Chatbot API is running",
        "total_logs": len(scored_df),
        "llm_model": "llama3.2",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "data_loaded": True,
        "embedding_model_loaded": True,
        "total_logs": len(scored_df),
    }


@app.get("/anomalies")
def anomalies(limit: int = 10):
    return {
        "total": limit,
        "anomalies": get_top_anomalies(raw_df, limit=limit),
    }


@app.get("/risk-summary")
def risk_summary(limit: int = 5):
    return {
        "total": limit,
        "machines": get_machine_risk_summary(raw_df, limit=limit),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    retrieved_contexts = retriever.retrieve(
        question=request.question,
        top_k=request.top_k,
    )

    top_risk_contexts = get_top_anomalies(
        raw_df,
        limit=request.top_k,
    )

    machine_risk_summary = get_machine_risk_summary(
        raw_df,
        limit=request.top_k,
    )

    machine_risk_summary_text = "\n".join(
        [
            (
                f"- {item['machine_id']} | "
                f"max_risk_score={item['max_risk_score']} | "
                f"avg_risk_score={item['avg_risk_score']} | "
                f"high_risk_count={item['high_risk_count']} | "
                f"main_risk_drivers={', '.join(item['main_risk_drivers'])} | "
                f"max_vibration={item['max_vibration']} | "
                f"max_defect_count={item['max_defect_count']} | "
                f"max_downtime_min={item['max_downtime_min']} | "
                f"top_log={item['top_risk_log']}"
            )
            for item in machine_risk_summary
        ]
    )

    top_risk_context_text = "\n".join(
        [
            (
                f"- [{item['timestamp']}] {item['machine_id']} | "
                f"risk_score={item['risk_score']} | "
                f"status={item['anomaly_status']} | "
                f"temperature={item['temperature']}C | "
                f"vibration={item['vibration']}mm/s | "
                f"pressure={item['pressure']}bar | "
                f"rpm={item['rpm']} | "
                f"output={item['output_qty']} | "
                f"defects={item['defect_count']} | "
                f"downtime={item['downtime_min']} minutes | "
                f"{item['log_message']}"
            )
            for item in top_risk_contexts
        ]
    )

    retrieved_context_text = "\n".join(
        [
            (
                f"- [{item['timestamp']}] {item['machine_id']} | "
                f"similarity_score={item['similarity_score']} | "
                f"risk_score={item['risk_score']} | "
                f"status={item['anomaly_status']} | "
                f"{item['log_message']}"
            )
            for item in retrieved_contexts
        ]
    )

    prompt = f"""
You are an AI assistant for predictive maintenance and production quality control.

Answer the user's question using only the provided production log context.
Do not invent causes that are not supported by the logs.
If the logs mainly show downtime issues, say downtime is the main risk evidence.
If the logs mainly show abnormal vibration, say vibration is the main risk evidence.
If the logs mainly show high defect count, say defect count is the main risk evidence.
If a machine has high risk_score or high_risk status, explain it using the actual values provided.

Required answer structure:
1. Summary
2. Risk Evidence
3. Recommended Maintenance Actions
4. Confidence / Caveat

Machine-level risk summary:
{machine_risk_summary_text}

Top anomaly context sorted by risk score:
{top_risk_context_text}

Retrieved context related to the question:
{retrieved_context_text}

User question:
{request.question}

Answer:
"""

    answer = assistant.generate(prompt)

    return {
        "question": request.question,
        "answer": answer,
        "machine_risk_summary": machine_risk_summary,
        "top_risk_context": top_risk_contexts,
        "retrieved_context": retrieved_contexts,
    }