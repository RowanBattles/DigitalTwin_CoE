"""Draft test questions -> testset.csv (review it by hand!)."""
import asyncio
import json

import pandas as pd
from qdrant_client import models

from common import *


async def main():
    only_docs = None
    if SOURCE_FIELD:  # ask only about files that are in docs/
        only_docs = models.Filter(must=[models.FieldCondition(
            key=SOURCE_FIELD,
            match=models.MatchAny(any=[p.name for p in DOCS_DIR.iterdir()]))])
    points = qdrant.query_points(
        COLLECTION, query=models.SampleQuery(sample=models.Sample.RANDOM),
        query_filter=only_docs, limit=N_QUESTIONS, with_payload=True).points
    if not points:
        raise SystemExit("No chunks found. Check SOURCE_FIELD and the names in docs/.")
    rows = []
    for p in points:
        out, _ = await chat(
            "Write one question a real user might ask that this passage answers. "
            "It must make sense without seeing the passage. Do not copy its wording. "
            'Reply with JSON only: {"question": "...", "answer": "..."}',
            p.payload[TEXT_FIELD],
        )
        try:
            qa = json.loads(out.strip().removeprefix("```json").strip("`\n "))
            rows.append({"question": qa["question"], "reference": qa["answer"],
                         "source_id": str(p.id)})
        except (ValueError, KeyError):
            print("skipped unparseable output for", p.id)
    pd.DataFrame(rows).to_csv("testset.csv", index=False)
    print(f"wrote {len(rows)} rows to testset.csv")


asyncio.run(main())
