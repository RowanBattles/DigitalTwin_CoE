"""Settings and code shared by all the scripts."""
import os
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness

# ---- EDIT THESE ----
QDRANT_URL = "https://qdrant.timo-schroeder.me:443"
COLLECTIONS = ["companies", "proposals", "quality", "vision"]   # one or more, all indexed with EMBED_MODEL
TEXT_FIELD = "text"        # payload key that holds the chunk text
VECTOR_NAME = None         # set if your collection uses named vectors
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # MUST match indexing
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"          # English only
ANSWER_MODEL = os.environ["ANSWER_MODEL"]   # model being tested
JUDGE_MODEL = os.environ["JUDGE_MODEL"]     # model doing the grading
N_QUESTIONS = 50
TOP_K = 5                  # chunks given to the LLM
CANDIDATES = 30            # chunks fetched before reranking
DOCS_DIR = Path("docs")    # documents given directly to the LLM (.txt .md .pdf)
SOURCE_FIELD = None        # payload key holding the file name, e.g. "source"
# --------------------

qdrant = QdrantClient(url=QDRANT_URL, api_key=os.getenv("QDRANT_API_KEY"))
llm = AsyncOpenAI()  # reads OPENAI_API_KEY and OPENAI_BASE_URL


def point_key(collection, point):
    """IDs can repeat between collections, so include the collection name."""
    return f"{collection}:{point.id}"


async def chat(system, user):
    r = await llm.chat.completions.create(
        model=ANSWER_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return r.choices[0].message.content, r.usage.prompt_tokens


async def answer(question, context=""):
    """Same instructions for every variant, so only the context differs."""
    if not context:
        return await chat("Answer concisely. If you don't know, say you don't know.", question)
    return await chat(
        "Answer concisely using the context. If it is not there, say you don't know.",
        f"Context:\n{context}\n\nQuestion: {question}")


async def evaluate(name, get_context):
    """get_context(question) -> (context_text, retrieved_hits or None)."""
    judge = llm_factory(JUDGE_MODEL, client=llm, max_tokens=4096)
    correctness = FactualCorrectness(llm=judge)
    faithfulness = Faithfulness(llm=judge)
    recall = ContextRecall(llm=judge)

    rows = []
    tests = pd.read_csv("testset.csv", dtype=str)
    for n, t in enumerate(tests.itertuples(), 1):
        context, hits = get_context(t.question)
        text, tokens = await answer(t.question, context)
        row = {"question": t.question, "reference": t.reference, "answer": text,
               "prompt_tokens": tokens}
        row["correctness"] = (await correctness.ascore(
            response=text, reference=t.reference)).value
        if hits is not None:
            contexts = [h.payload[TEXT_FIELD] for h in hits]
            if isinstance(t.source_id, str):
                ids = [h.payload["_key"] for h in hits]
                rank = ids.index(t.source_id) + 1 if t.source_id in ids else 0
                row["hit"] = int(rank > 0)
                row["mrr"] = 1 / rank if rank else 0.0
            row["context_recall"] = (await recall.ascore(
                user_input=t.question, retrieved_contexts=contexts,
                reference=t.reference)).value
            row["faithfulness"] = (await faithfulness.ascore(
                user_input=t.question, response=text,
                retrieved_contexts=contexts)).value
        rows.append(row)
        pd.DataFrame(rows).to_csv(f"results_{name}.csv", index=False)
        print(f"{n}/{len(tests)}")
    print(pd.DataFrame(rows).mean(numeric_only=True).round(3).to_string())
