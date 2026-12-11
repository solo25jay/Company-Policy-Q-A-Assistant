import asyncio
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx

from evaluate import check_reply, csv_text, grade, question_list, save_json
from server import create_app
from src.policies import (
    ROOT,
    Section,
    bm25_scores,
    calculations,
    compose_answer,
    load_sections,
    question_parts,
    ranked_scores,
    rank_sections,
)
from src.rag import INDEX, Assistant, refusal


def section(body, title="Travel"):
    return Section("example", "2", title, "## 2. Details\n" + body)


class PolicyTests(unittest.TestCase):
    def test_numbered_sections_preserve_quotes(self):
        sections = load_sections(ROOT / "policies")
        self.assertEqual(len(sections), 48)
        self.assertEqual(len({s.doc_id for s in sections}), 10)
        for s in sections:
            source = (ROOT / "policies" / (s.doc_id + ".md")).read_text(
                encoding="utf-8"
            )
            self.assertIn(s.citation()["quote"], source)
            self.assertNotIn("\n## ", s.body)

    def test_cosine_retrieval(self):
        leave, hotel = section("Annual leave"), section("Hotel cap")
        self.assertEqual(
            rank_sections("leave", [1, 0], [hotel, leave], [[0, 1], [1, 0]]),
            [leave, hotel],
        )
        with self.assertRaises(ValueError):
            rank_sections("leave", [1, 0], [leave], [])

    def test_bm25_and_reciprocal_rank_fusion_recover_exact_terms(self):
        remote = section("Remote work schedule", "Remote policy")
        leave = section("Annual leave balance", "Annual leave")
        travel = section(
            "Submit international trip requests 21 days before departure.",
            "International travel",
        )
        sections = [remote, leave, travel]
        query = "international trip request"
        lexical = bm25_scores(query, sections)
        self.assertEqual(lexical[:2], [0.0, 0.0])
        self.assertGreater(lexical[2], 0)

        ranked = ranked_scores(
            query,
            [1, 0],
            sections,
            [[1, 0], [0.8, 0.6], [-1, 0]],
        )
        self.assertIs(ranked[0][0], travel)

    def test_bm25_empty_query_has_zero_scores(self):
        sections = [section("Annual leave"), section("Hotel cap")]
        self.assertEqual(bm25_scores("  ?!  ", sections), [0.0, 0.0])

    def test_split_preserves_subjects_and_conditions(self):
        q = "The company funded a qualification. If I resign 9 months after completing it, what do I owe, and what happens to my unused annual leave?"
        a, b = question_parts(q)
        self.assertIn("company funded", a)
        self.assertIn("If I resign", b)
        self.assertNotIn("company funded", b)
        self.assertIn(
            "carry over",
            question_parts("How many days may I carry over, and when must I use them?")[
                1
            ],
        )
        self.assertEqual(
            len(question_parts("What is my budget for courses and books?")), 1
        )

    def test_hotel_and_approval_boundaries(self):
        rules = [
            section("- Domestic hotels: maximum NGN 90,000 per night."),
            section(
                "- Items up to NGN 60,000: manager approval.\n- Items above NGN 60,000: manager and Finance approval."
            ),
        ]
        q = "A domestic hotel costs NGN 60,000 per night. Is it within the limit, and who approves my claim?"
        result = calculations(q, rules)
        self.assertIn("within", result[0])
        self.assertIn("manager approval.", result[1])
        result = calculations(q.replace("60,000", "95,000"), rules)
        self.assertIn("above", result[0])
        self.assertIn("manager and Finance approval.", result[1])
        self.assertEqual(calculations(q.replace("NGN", "USD"), rules), [])

    def test_repayment_from_source_and_explicit_scenario(self):
        rules = [
            section(
                "If the company pays for a course costing more than NGN 100,000, and the employee resigns within 18 months of completing it, the employee must repay 25% of the cost."
            )
        ]
        q = "The company paid NGN 500,000 for my course. If I resign 9 months after completing it, what do I owe?"
        self.assertIn("NGN 125,000", calculations(q, rules)[0])
        for old, new in [
            ("500,000", "80,000"),
            ("9 months", "20 months"),
            ("after completing", "before completing"),
            ("The company paid", "I personally paid"),
            ("500,000", "500,000 and NGN 250,000"),
        ]:
            self.assertEqual(calculations(q.replace(old, new), rules), [])

    def test_verifier_checks_quote_and_rendered_answer(self):
        s = section("- Keep receipts.")
        row = {
            "http_status": 200,
            "question": "Receipts?",
            "response": {
                "question": "Receipts?",
                "answered": True,
                "answer": compose_answer("Receipts?", [s]),
                "citations": [s.citation()],
            },
        }
        sources = {(s.doc_id, s.section): s}
        check_reply(row, sources)
        for change in [
            {"citations": []},
            {"citations": [{**s.citation(), "doc_id": "other"}]},
            {"citations": [{**s.citation(), "quote": "Invented"}]},
            {"answer": "No receipts needed."},
        ]:
            with self.assertRaises(ValueError):
                check_reply({**row, "response": {**row["response"], **change}}, sources)

    def test_csv_round_trips_commas_quotes_newlines(self):
        row = {"id": "1", "question": "A, B?", "answer": 'line "one"\nline two'}
        parsed = list(csv.DictReader(io.StringIO(csv_text([row]))))
        self.assertEqual(parsed[0]["answer"], row["answer"])
        self.assertEqual(parsed[0]["question"], row["question"])

    def test_incomplete_or_stale_run_cannot_be_graded(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_json(folder / "raw.json", {"rows": []})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                grade(folder, folder / "results.csv", False)
            rows = [
                {
                    **q,
                    "http_status": 200,
                    "response": refusal(q["question"]),
                    "error": None,
                }
                for q in question_list()
            ]
            save_json(folder / "raw.json", {"rows": rows})
            save_json(
                folder / "review.json",
                {
                    q["id"]: {
                        "outcome": "correct_refusal",
                        "response_sha256": "obsolete",
                        "notes": "",
                    }
                    for q in rows
                },
            )
            with self.assertRaisesRegex(ValueError, "needs review"):
                grade(folder, folder / "results.csv", False)


class EvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.section = section("- Keep receipts.")
        reranker = Mock()
        reranker.rank.return_value = [(self.section, -1)]
        self.assistant = Assistant(None, reranker)
        self.assistant.sections = [self.section]
        self.assistant.vectors = [[1]]
        self.assistant.embed = AsyncMock(side_effect=lambda texts: [[1] for _ in texts])

    async def test_selector_context_and_exact_quote(self):
        chat = self.assistant.chat = AsyncMock(
            side_effect=[{"index": 1}, {"reason": "explicit rule", "supported": True}]
        )
        result = await self.assistant.ask("  Keep receipts? ")
        self.assertEqual(result["question"], "  Keep receipts? ")
        self.assertEqual(result["citations"], [self.section.citation()])
        payload = json.loads(chat.await_args_list[0].args[0][1]["content"])
        self.assertEqual([p["text"] for p in payload["passages"]], [self.section.text])

    async def test_eighth_retrieval_candidate_can_reach_selector_after_reranking(self):
        candidates = [
            section(f"Policy detail {index}", f"Policy {index}")
            for index in range(1, 9)
        ]
        self.assistant.sections = candidates
        self.assistant.vectors = [[1, 0] for _ in candidates]
        self.assistant.reranker.rank.return_value = [
            (candidate, 1.0) for candidate in [candidates[7], *candidates[:7]]
        ]
        self.assistant.chat = AsyncMock(return_value={"index": 1})

        selected = await self.assistant.select("policy detail", [1, 0])

        self.assertIs(selected, candidates[7])
        self.assertEqual(INDEX["properties"]["index"]["maximum"], 4)
        self.assertEqual(len(self.assistant.reranker.rank.call_args.args[1]), 8)
        payload = json.loads(
            self.assistant.chat.await_args.args[0][1]["content"]
        )
        self.assertEqual(len(payload["passages"]), 4)

    async def test_weak_match_and_missing_part_refuse_entire_question(self):
        self.assistant.chat = AsyncMock(
            side_effect=[
                {"index": 1},
                {"reason": "different topic", "supported": False},
            ]
        )
        self.assertEqual(await self.assistant.ask("Other?"), refusal("Other?"))
        self.assistant.chat = AsyncMock(
            side_effect=[
                {"index": 1},
                {"reason": "explicit rule", "supported": True},
                {"index": 0},
            ]
        )
        q = "What receipts are needed and what is the pension rate?"
        self.assertEqual(await self.assistant.ask(q), refusal(q))

    async def test_invalid_provider_decisions_raise(self):
        for outputs in [
            [{"index": True}],
            [{"index": 99}],
            [{"index": 1}, {"reason": "missing decision"}],
        ]:
            self.assistant.chat = AsyncMock(side_effect=outputs)
            with self.assertRaises(ValueError):
                await self.assistant.ask("Any receipts?")

    async def test_five_supported_questions_have_no_artificial_cutoff(self):
        self.assistant.select = AsyncMock(return_value=self.section)
        q = "What is A, and what is B, and what is C, and what is D, and what is E?"
        self.assertTrue((await self.assistant.ask(q))["answered"])
        self.assertEqual(self.assistant.select.await_count, 5)


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.handler = AsyncMock(side_effect=refusal)
        self.app = create_app(self.handler, timeout=0.1)
        self.app.state.ask = self.handler
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://local"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def test_health_and_json_errors(self):
        self.assertEqual((await self.client.get("/health")).json(), {"status": "ok"})
        for path, status in [("/unknown", 404), ("/ask", 405)]:
            r = await self.client.get(path)
            self.assertEqual(r.status_code, status)
            self.assertIn("error", r.json())
        r = await self.client.post(
            "/ask", content="{", headers={"content-type": "application/json"}
        )
        self.assertEqual(r.status_code, 400)
        self.assertEqual(
            (await self.client.post("/ask", content="text")).status_code, 415
        )

    async def test_validation_and_unicode_length(self):
        for data in [
            {},
            {"question": " "},
            {"question": 9},
            {"question": "x" * 1001},
            [],
        ]:
            self.assertEqual(
                (await self.client.post("/ask", json=data)).status_code, 422
            )
        q = "🌍" * 1000
        self.assertEqual(
            (await self.client.post("/ask", json={"question": q})).json(), refusal(q)
        )
        self.assertEqual(
            (
                await self.client.post("/ask", json={"question": "z" * 17000})
            ).status_code,
            413,
        )

    async def test_provider_failure_is_not_a_refusal(self):
        self.handler.side_effect = RuntimeError("provider unavailable")
        r = await self.client.post("/ask", json={"question": "q"})
        self.assertEqual(r.status_code, 500)
        self.assertEqual(set(r.json()), {"error"})

    async def test_deadline_cancels_work(self):
        cancelled = asyncio.Event()

        async def slow(question):
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        self.handler.side_effect = slow
        r = await self.client.post("/ask", json={"question": "q"})
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.json(), {"error": "Request timed out"})
        self.assertTrue(cancelled.is_set())
