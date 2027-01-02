"""No RAG: the whole documents go into the prompt.
python no_rag.py            # with the files in docs/
python no_rag.py --no-docs  # model knowledge only
"""
import asyncio
import sys

from pypdf import PdfReader

from common import *


def read(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


if "--no-docs" in sys.argv:
    name, context = "closed_book", ""
else:
    files = sorted(p for p in DOCS_DIR.iterdir()
                   if p.suffix.lower() in {".txt", ".md", ".pdf"})
    if not files:
        raise SystemExit("No .txt, .md or .pdf files in docs/")
    name = "full_docs"
    context = "\n\n".join(f"=== {p.name} ===\n{read(p)}" for p in files)
    print(f"{len(files)} files, roughly {len(context) // 4:,} tokens per question")

asyncio.run(evaluate(name, lambda question: (context, None)))
