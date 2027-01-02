"""RAG + reranking: fetch more chunks, keep the best TOP_K."""
import asyncio

from fastembed.rerank.cross_encoder import TextCrossEncoder

from common import *
from rag import embedder, retrieve

reranker = TextCrossEncoder(RERANK_MODEL)


def rerank(reranker, question, hits):
    scores = list(reranker.rerank(question, [h.payload[TEXT_FIELD] for h in hits]))
    order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
    return [hits[i] for i in order[:TOP_K]]


def get_context(question):
    hits = rerank(reranker, question, retrieve(embedder, question, CANDIDATES))
    return "\n---\n".join(h.payload[TEXT_FIELD] for h in hits), hits


asyncio.run(evaluate("rag_rerank", get_context))
