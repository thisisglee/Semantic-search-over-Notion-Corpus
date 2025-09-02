import os
import math
import json
from typing import List, Tuple
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Access the keys using os.getenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# 1) Put your notes here (or load from files)
NOTES = [
    {"id": "n1",
        "text": "Set up Next.js 14 with Tailwind and i18n (next-intl)."},
    {"id": "n2", "text": "Ubuntu server: pm2 for FastAPI on 127.0.0.1:8000 behind nginx."},
    {"id": "n3", "text": "Vue 3 + Inertia form with bilingual labels and PDF export."},
    {"id": "n4", "text": "Google Maps AdvancedMarkerElement for address pin and responsive embed."},
    {"id": "n5", "text": "RAG: chunk docs, compute embeddings, retrieve top-k by cosine similarity."},
]

# Persona pattern and interview pattern
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=[n["text"] for n in NOTES],
    encoding_format="float"
)

print(response)
