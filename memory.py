import os
import pandas as pd
import numpy as np
import uuid
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load your dataset
df = pd.read_csv("dataset/train_set.csv")
df = df.dropna(subset=["analyst_reasoning"])
df["analyst_reasoning"] = df["analyst_reasoning"].str.strip()

# Create reasoning memory
memory = []
for _, row in df.iterrows():
    memory.append({
        "memory_id": str(uuid.uuid4()),
        "hs_text": row["hs_text"],
        "target_group": row.get("target_group", ""),
        "hs_type": row.get("hs_type", ""),
        "reasoning": row["analyst_reasoning"],
        "retrieval_query": row.get("retrieval_query", ""),
        "retrieved_evidence": row.get("retrieved_evidence", ""),
        "counterspeech": row.get("counterspeech", "")
    })

# Generate embeddings
embedder = SentenceTransformer('./memory/hate_embedder_v5')

hatespeech = [m["hs_text"] for m in memory]
embeddings = embedder.encode(hatespeech, normalize_embeddings=True)

# Attach embeddings to each memory item
for i, emb in enumerate(embeddings):
    memory[i]["embedding"] = emb

# Save the unified reasoning memory
pickle.dump(memory, open("urm_hs_v5.pkl", "wb"))
print(f"Memory built and saved with {len(memory)} entries.")