import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-small"

NOTES = [
    {"id": "n1",
        "text": "Set up Next.js 14 with Tailwind and i18n (next-intl)."},
    {"id": "n2", "text": "Ubuntu server: pm2 for FastAPI on 127.0.0.1:8000 behind nginx."},
    {"id": "n3", "text": "Vue 3 + Inertia form with bilingual labels and PDF export."},
    {"id": "n4", "text": "Google Maps AdvancedMarkerElement for address pin and responsive embed."},
    {"id": "n5", "text": "RAG: chunk docs, compute embeddings, retrieve top-k by cosine similarity."},
]

# 1) Embed notes -> NumPy matrix (N x D)
texts = [n["text"] for n in NOTES]
emb_res = client.embeddings.create(model=EMBED_MODEL, input=texts)
note_mat = np.array([d.embedding for d in emb_res.data], dtype=np.float32)

# Normalize rows once so cosine = dot
note_mat /= np.linalg.norm(note_mat, axis=1, keepdims=True)


def semantic_search(query: str, top_k: int = 3):
    q_vec = client.embeddings.create(model=EMBED_MODEL, input=[
                                     query]).data[0].embedding
    q = np.array(q_vec, dtype=np.float32)
    q = q / np.linalg.norm(q)

    # cosine = dot since everything is L2-normalized
    scores = note_mat @ q
    top_idx = np.argsort(-scores)[:top_k]
    return [(NOTES[i]["id"], NOTES[i]["text"], float(scores[i])) for i in top_idx]


if __name__ == "__main__":
    query = "How do I pin an address on a map?"
    for id_, text, score in semantic_search(query):
        print(f"{id_} | score={score:.4f}\n{text}\n")
