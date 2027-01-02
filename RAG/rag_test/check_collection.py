"""Print what you need for the settings in common.py. Needs no LLM."""
import os

from qdrant_client import QdrantClient

URL = "http://localhost:6333"  # change if Qdrant runs elsewhere

client = QdrantClient(url=URL, api_key=os.getenv("QDRANT_API_KEY"))
for c in client.get_collections().collections:
    info = client.get_collection(c.name)
    print(f"\nCOLLECTION: {c.name} ({info.points_count} points)")
    print("vectors:", info.config.params.vectors)
    print("sparse vectors:", info.config.params.sparse_vectors)
    points, _ = client.scroll(c.name, limit=1, with_payload=True)
    for p in points:
        for key, value in (p.payload or {}).items():
            print(f"  payload {key!r}: {str(value)[:100]!r}")
