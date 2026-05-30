# Predictive Maintenance AI Chatbot

An AI chatbot MVP for production-data analytics, anomaly detection, machine-level risk summarization, and predictive-maintenance decision support.

This project demonstrates how production machine logs can be processed, scored, retrieved, and explained using a combination of data preprocessing, anomaly detection, semantic retrieval, local LLM inference, and FastAPI REST APIs.

---

## Overview

Manufacturing maintenance decisions often depend on machine logs, sensor readings, downtime reports, defect counts, and operator notes. Manually analyzing this information can be slow, inconsistent, and difficult to scale.

This project builds a predictive-maintenance AI chatbot that can analyze production machine logs, detect abnormal behavior, rank machines by maintenance risk, retrieve relevant operational context, and generate explainable maintenance recommendations using a local LLM.

The project is designed as an AI engineering MVP for production-data analytics, predictive maintenance, and quality-control decision support.

---

## Key Objectives

The main objectives of this project are:

* Generate structured production machine logs for MVP testing
* Detect abnormal machine behavior from sensor and production metrics
* Rank machines based on maintenance risk
* Retrieve relevant machine-log context using semantic embeddings
* Generate explainable chatbot responses using a local Ollama LLM
* Expose the system through FastAPI REST endpoints
* Provide a reproducible project structure for AI engineering portfolio review

---

## Features

* Synthetic production log generation
* Machine sensor data preprocessing
* Anomaly detection using IsolationForest
* Rule-based and model-based risk scoring
* Machine-level risk aggregation
* Semantic retrieval using SentenceTransformers
* Local LLM response generation using Ollama
* FastAPI REST API
* Swagger API documentation
* Explainable maintenance recommendation output
* Structured response containing:

  * chatbot answer
  * machine risk summary
  * top anomaly evidence
  * retrieved production-log context

---

## Tech Stack

* Python
* Pandas
* NumPy
* scikit-learn
* FastAPI
* SentenceTransformers
* LangChain / LangChain Ollama
* Ollama
* REST API
* Git / GitHub

Optional future extension:

* PostgreSQL for chat history and prediction evidence logging

---

## Project Structure

```text
predictive-chatbot/
├── backend/
│   ├── __init__.py
│   ├── anomaly.py
│   ├── llm.py
│   ├── main.py
│   └── retriever.py
├── data/
│   └── production_logs.csv
├── docs/
│   ├── project-summary.md
│   └── sample-chat-request.json
├── scripts/
│   └── generate_sample_data.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

This project uses a synthetic production machine-log dataset generated for MVP demonstration.

The dataset is generated using:

```text
scripts/generate_sample_data.py
```

Generated dataset location:

```text
data/production_logs.csv
```

The dataset contains **1,200 production log records** across five machines:

* `M-01`
* `M-02`
* `M-03`
* `M-04`
* `M-05`

Each production log contains:

| Column         | Description                           |
| -------------- | ------------------------------------- |
| `timestamp`    | Production log timestamp              |
| `machine_id`   | Machine identifier                    |
| `temperature`  | Machine temperature reading           |
| `vibration`    | Machine vibration reading             |
| `pressure`     | Machine pressure reading              |
| `rpm`          | Machine RPM                           |
| `output_qty`   | Production output quantity            |
| `defect_count` | Number of detected production defects |
| `downtime_min` | Machine downtime duration in minutes  |
| `status`       | Machine condition label               |
| `log_message`  | Natural-language machine log summary  |

The data is synthetic and should not be interpreted as real manufacturing data.

---

## Anomaly Detection

The anomaly-detection workflow combines machine-learning-based anomaly detection and rule-based risk scoring.

### Features Used

The following features are used for anomaly detection:

* temperature
* vibration
* pressure
* RPM
* output quantity
* defect count
* downtime minutes

### Method

The anomaly-detection pipeline includes:

1. Data loading using Pandas
2. Feature preprocessing
3. Feature scaling using StandardScaler
4. Anomaly detection using IsolationForest
5. Rule-based risk scoring using z-scores
6. Combined risk scoring
7. Machine-level risk aggregation

### Output

The system calculates:

* row-level anomaly status
* model anomaly score
* rule-based risk score
* combined risk score
* machine-level maximum risk score
* average risk score
* high-risk count
* main risk drivers

Example risk drivers:

* abnormal vibration
* high defect count
* downtime spike
* high temperature
* low production output
* pressure deviation

---

## Machine-Level Risk Summary

The `/risk-summary` endpoint aggregates risk at the machine level.

Example output:

| Machine | Max Risk Score | Main Risk Drivers                                         |
| ------- | -------------: | --------------------------------------------------------- |
| M-05    |         1.3385 | abnormal vibration, high defect count                     |
| M-02    |         1.3274 | high defect count, downtime spike, high temperature       |
| M-03    |         1.3194 | abnormal vibration, downtime spike, low production output |

This makes the chatbot more explainable because it does not only retrieve similar logs, but also ranks machines based on anomaly severity.

---

## RAG Chatbot Workflow

The chatbot uses a retrieval-augmented generation workflow.

```text
Production Logs
        ↓
Preprocessing and Anomaly Detection
        ↓
Machine-Level Risk Summary
        ↓
SentenceTransformer Embedding Retrieval
        ↓
Relevant Context Selection
        ↓
Ollama Local LLM
        ↓
Explainable Maintenance Recommendation
```

The chatbot response includes:

1. Summary
2. Risk Evidence
3. Recommended Maintenance Actions
4. Confidence / Caveat

---

## API Endpoints

| Method | Endpoint        | Description                          |
| ------ | --------------- | ------------------------------------ |
| GET    | `/`             | API root status                      |
| GET    | `/health`       | Health check                         |
| GET    | `/anomalies`    | Return top anomaly logs              |
| GET    | `/risk-summary` | Return machine-level risk ranking    |
| POST   | `/chat`         | Ask predictive-maintenance questions |

---

## How to Run

### 1. Clone Repository

```bash
git clone https://github.com/tottifawwazr/predictive-maintenance-ai-chatbot.git
cd predictive-maintenance-ai-chatbot
```

If your local folder name is different, for example `predictive-chatbot`, enter that folder instead.

---

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

---

### 3. Activate Virtual Environment

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Command Prompt:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Generate Sample Dataset

```bash
python scripts/generate_sample_data.py
```

This will generate:

```text
data/production_logs.csv
```

---

### 6. Install Ollama

Install Ollama from the official website or use the Windows install command:

```powershell
irm https://ollama.com/install.ps1 | iex
```

Check installation:

```bash
ollama --version
```

---

### 7. Pull Local LLM Model

```bash
ollama pull llama3.2
```

Check installed models:

```bash
ollama list
```

---

### 8. Run FastAPI Server

```bash
python -m uvicorn backend.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Example API Usage

### Health Check

Endpoint:

```text
GET /health
```

Example response:

```json
{
  "status": "ok",
  "data_loaded": true,
  "embedding_model_loaded": true,
  "total_logs": 1200
}
```

---

### Get Top Anomalies

Endpoint:

```text
GET /anomalies?limit=5
```

This endpoint returns row-level anomaly evidence sorted by risk score.

---

### Get Machine Risk Summary

Endpoint:

```text
GET /risk-summary?limit=5
```

This endpoint returns machine-level risk ranking.

Example response structure:

```json
{
  "total": 5,
  "machines": [
    {
      "machine_id": "M-05",
      "max_risk_score": 1.3385,
      "avg_risk_score": 0.4399,
      "high_risk_count": 22,
      "main_risk_drivers": [
        "abnormal vibration",
        "high defect count"
      ],
      "max_vibration": 6.38,
      "max_defect_count": 37,
      "max_downtime_min": 128
    }
  ]
}
```

---

### Chat Endpoint

Endpoint:

```text
POST /chat
```

Request body:

```json
{
  "question": "Which machines have the highest maintenance risk and why?",
  "top_k": 5
}
```

Example response structure:

```json
{
  "question": "Which machines have the highest maintenance risk and why?",
  "answer": "1. Summary ...",
  "machine_risk_summary": [],
  "top_risk_context": [],
  "retrieved_context": []
}
```

The response includes:

* natural-language chatbot answer
* machine-level risk summary
* top anomaly context sorted by risk score
* retrieved log context based on semantic similarity

---

## Example Chatbot Output

Question:

```text
Which machines have the highest maintenance risk and why?
```

Example answer:

```text
1. Summary
The top three machines with the highest maintenance risk are M-05, M-02, and M-03.

2. Risk Evidence
M-05 shows abnormal vibration patterns, M-02 shows high defect count and downtime spikes, and M-03 shows abnormal vibration and downtime risk indicators.

3. Recommended Maintenance Actions
Perform vibration analysis for M-05 and M-03, inspect M-02 for quality-control and defect-related issues, and prioritize downtime investigation for machines with repeated downtime spikes.

4. Confidence / Caveat
The assessment is based on synthetic production logs and should be validated with real production data before operational use.
```

---

## Current MVP Result

The project successfully implements:

* synthetic production data generation
* anomaly detection using IsolationForest
* machine-level risk ranking
* semantic retrieval using SentenceTransformers
* local LLM response generation using Ollama
* FastAPI API endpoints
* explainable maintenance recommendations

The chatbot can answer questions such as:

* Which machines have the highest maintenance risk?
* Why is a machine considered high risk?
* What maintenance actions should be prioritized?
* Which logs indicate abnormal vibration or downtime?
* What production patterns suggest quality-control issues?

---

## Limitations

Current limitations:

* Dataset is synthetic
* No real production machine data is used
* No live sensor streaming
* No production database deployment yet
* No monitoring dashboard yet
* No authentication layer
* LLM output still requires human validation
* The project is designed for MVP demonstration, not production deployment

---

## Future Improvements

Planned improvements:

* Add PostgreSQL logging for chat history and prediction evidence
* Add a dashboard for risk monitoring
* Add real-time data ingestion
* Add Docker support
* Add frontend interface
* Add model evaluation report
* Add alerting for high-risk machines
* Add production deployment configuration
* Add confidence-threshold calibration
* Add human-in-the-loop maintenance review workflow
* Evaluate the system on real production machine logs

---

## Suggested CV Description

**Predictive Maintenance and Production Data AI Chatbot**
**Tools:** Python, Pandas, NumPy, scikit-learn, FastAPI, SentenceTransformers, LangChain, Ollama, REST API

* Built a predictive-maintenance AI chatbot MVP using synthetic production machine logs, anomaly detection, semantic retrieval, and a local Ollama LLM to support maintenance and quality-control decision-making.
* Developed preprocessing and anomaly-detection workflows with Pandas, NumPy, and IsolationForest to identify abnormal vibration, defect count, downtime, output, temperature, pressure, and RPM patterns.
* Implemented machine-level risk aggregation and retrieval-augmented generation through FastAPI, returning ranked risk summaries, top anomaly evidence, retrieved log context, and explainable maintenance recommendations.

---

## Notes

This project is intentionally designed as an MVP. It prioritizes a working AI pipeline over production infrastructure.

The current version demonstrates the following AI engineering workflow:

```text
Synthetic Production Logs
        ↓
Preprocessing
        ↓
Anomaly Detection
        ↓
Machine-Level Risk Summary
        ↓
Semantic Retrieval
        ↓
Ollama Local LLM
        ↓
FastAPI Chatbot Response
```

---

## Author

**Totti Fawwaz Reda**

Project: Predictive Maintenance AI Chatbot

---

## Status

Project status: **MVP Completed**

Completed components:

* synthetic production dataset generation
* anomaly detection baseline
* machine-level risk summary
* semantic retrieval
* Ollama local LLM response
* FastAPI REST API
* `/chat` predictive-maintenance endpoint
