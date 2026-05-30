# Project Summary

This project is a predictive-maintenance AI chatbot MVP for production-data analytics.

The system processes synthetic machine logs, detects abnormal production patterns, ranks machines by maintenance risk, retrieves relevant context using semantic embeddings, and generates explainable maintenance recommendations using a local Ollama LLM.

## Core Components

- Synthetic production log generation
- Data preprocessing using Pandas and NumPy
- Anomaly detection using scikit-learn IsolationForest
- Machine-level risk aggregation
- Semantic retrieval using SentenceTransformers
- Local LLM generation using Ollama
- FastAPI REST API

## Key Output

The chatbot can answer questions such as:

- Which machines have the highest maintenance risk?
- Why is a machine considered high risk?
- What maintenance actions should be prioritized?
- What production patterns indicate abnormal behavior?

## MVP Result

The API successfully returns:

- ranked machine risk summaries
- top anomaly evidence
- retrieved production-log context
- explainable maintenance recommendations
