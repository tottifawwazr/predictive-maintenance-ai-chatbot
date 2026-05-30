import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class ProductionLogRetriever:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.documents = self.df["log_message"].tolist()
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.embeddings = self.embedding_model.encode(
            self.documents,
            normalize_embeddings=True
        )

    def retrieve(self, question: str, top_k: int = 5):
        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True
        )[0]

        scores = np.dot(self.embeddings, query_embedding)
        top_indices = scores.argsort()[-top_k:][::-1]

        contexts = []

        for idx in top_indices:
            row = self.df.iloc[int(idx)]
            contexts.append({
                "similarity_score": round(float(scores[idx]), 4),
                "timestamp": str(row["timestamp"]),
                "machine_id": row["machine_id"],
                "risk_score": round(float(row["risk_score"]), 4),
                "anomaly_status": row["anomaly_status"],
                "log_message": row["log_message"],
            })

        return contexts
