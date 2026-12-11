"""Print and save the highest-ranked sections before passage selection."""

import asyncio
import csv
import os

import httpx

from .policies import ROOT, ranked_scores
from .rag import Assistant


async def main():
    from evaluate import save_json

    with (ROOT / "Test_questions.csv").open(encoding="utf-8-sig", newline="") as stream:
        questions = list(csv.DictReader(stream))
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/"
    async with httpx.AsyncClient(base_url=url, timeout=120, trust_env=False) as client:
        assistant = Assistant(client, None)
        sections = assistant.sections
        vectors = await assistant.embed(
            ["search_document: " + s.title + "\n" + s.text for s in sections]
        )
        queries = await assistant.embed(
            ["search_query: " + q["question"] for q in questions]
        )
    rows = []
    for q, vector in zip(questions, queries, strict=True):
        ranked = ranked_scores(q["question"], vector, sections, vectors)
        rows.append(
            {
                **q,
                "retrieved": [
                    {"doc_id": s.doc_id, "section": s.section, "score": score}
                    for s, score in ranked
                ],
            }
        )
    save_json(ROOT / "results/retrieval.json", rows)
    print("Saved retrieval diagnostics to results/retrieval.json")


if __name__ == "__main__":
    asyncio.run(main())
