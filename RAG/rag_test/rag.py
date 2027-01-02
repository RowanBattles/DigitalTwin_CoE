"""Plain RAG: the top chunks from Qdrant go into the prompt."""
import asyncio

from fastembed import TextEmbedding

from common import *

embedder = TextEmbedding(EMBED_MODEL)


def retrieve(embedder, question, limit):
    """Search every collection, then keep the best matches overall."""
    vector = next(iter(embedder.query_embed(question))).tolist()
    hits = []
    for name in COLLECTIONS:
        found = qdrant.query_points(name, query=vector, using=VECTOR_NAME,
                                    limit=limit, with_payload=True).points
        for point in found:
            point.payload["_key"] = point_key(name, point)
        hits += found
    # Assumes cosine or dot distance (higher score = better) in all of them.
    return sorted(hits, key=lambda h: h.score, reverse=True)[:limit]


def get_context(question):
    hits = retrieve(embedder, question, TOP_K)
    return "\n---\n".join(h.payload[TEXT_FIELD] for h in hits), hits


if __name__ == "__main__":
    asyncio.run(evaluate("rag", get_context))
