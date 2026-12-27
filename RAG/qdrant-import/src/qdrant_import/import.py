"""Import Markdown files into Qdrant and search them.

  python ingest_markdown.py add ./markdown
  python ingest_markdown.py search "your question"
"""
import os
import re
import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

COLLECTION = "proposals"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK = 500  # characters; this model only reads short texts

client = QdrantClient(
    url=os.getenv("QDRANT_URL", "https://qdrant.timo-schroeder.me:443"),
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=60,
)


def chunks(markdown):
    """Split at headings, then into pieces of up to CHUNK characters."""
    for section in re.split(r"(?m)^(?=#{1,6} )", markdown):
        match = re.match(r"#{1,6} (.*)", section)
        heading = match.group(1).strip() if match else ""
        body = section[match.end():] if match else section
        text = ""
        for word in body.split():
            if text and len(text) + len(word) >= CHUNK:
                yield f"{heading}\n{text}".strip()
                text = ""
            text = f"{text} {word}".strip()
        if text:
            yield f"{heading}\n{text}".strip()


def add(folder):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=client.get_embedding_size(MODEL),
                distance=models.Distance.COSINE,
            ),
        )

    for path in sorted(Path(folder).rglob("*.md")):
        source = path.relative_to(folder).as_posix()
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}/{index}")),
                vector=models.Document(text=text, model=MODEL),
                payload={"source": source, "text": text},
            )
            for index, text in enumerate(chunks(path.read_text(encoding="utf-8")))
        ]
        if not points:
            print(f"SKIPPED {source}: no text")
            continue

        # Remove the old version of this file, so re-imports leave no leftovers
        client.delete(
            COLLECTION,
            points_selector=models.Filter(must=[models.FieldCondition(
                key="source", match=models.MatchValue(value=source))]),
        )
        client.upload_points(COLLECTION, points, batch_size=32, wait=True)
        print(f"{source}: {len(points)} chunks")


def search(question):
    result = client.query_points(
        COLLECTION,
        query=models.Document(text=question, model=MODEL),
        limit=5,
    )
    for hit in result.points:
        print(f"\n[{hit.score:.2f}] {hit.payload['source']}\n{hit.payload['text']}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("add", "search"):
        sys.exit(__doc__)
    {"add": add, "search": search}[sys.argv[1]](sys.argv[2])
