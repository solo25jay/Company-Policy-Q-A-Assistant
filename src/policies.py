"""Section retrieval, contextual question splitting and source-based answers."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADING = re.compile(r"^## (\d+)\. [^\n]+", re.MULTILINE)
CURRENCY = r"(NGN|USD|EUR|GBP)"
AMOUNT = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
MONEY = re.compile(r"\b" + CURRENCY + r"\s*" + AMOUNT + r"(?![\d,]\d)", re.IGNORECASE)
TOKEN = re.compile(r"[a-z0-9]+")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


@dataclass(frozen=True)
class Section:
    doc_id: str
    section: str
    title: str
    text: str

    @property
    def body(self):
        return self.text.partition("\n")[2].strip()

    def citation(self):
        return {"doc_id": self.doc_id, "section": self.section, "quote": self.body}


def load_sections(directory):
    sections = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text(encoding="utf-8-sig")
        title = re.search(r"^# (.+)$", text, re.MULTILINE)
        headings = list(HEADING.finditer(text))
        for i, heading in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            passage = Section(
                path.stem,
                heading[1],
                title[1] if title else path.stem,
                text[heading.start() : end].strip(),
            )
            if passage.body:
                sections.append(passage)
    if not sections:
        raise ValueError("No numbered policy sections found")
    return sections


def tokenize(text):
    return TOKEN.findall(text.casefold())


def bm25_scores(question, sections):
    """Return BM25 scores for the policy sections and the supplied query."""
    query_terms = Counter(tokenize(question))
    documents = [tokenize(s.title + " " + s.text) for s in sections]
    count = len(documents)
    if not count or not query_terms:
        return [0.0] * count

    lengths = [len(document) for document in documents]
    average_length = sum(lengths) / count or 1.0
    document_frequency = Counter(
        term for document in documents for term in set(document)
    )
    scores = []
    for document, length in zip(documents, lengths, strict=True):
        frequencies = Counter(document)
        score = 0.0
        for term, query_frequency in query_terms.items():
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log1p(
                (count - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            normalization = BM25_K1 * (
                1 - BM25_B + BM25_B * length / average_length
            )
            score += (
                query_frequency
                * inverse_frequency
                * frequency
                * (BM25_K1 + 1)
                / (frequency + normalization)
            )
        scores.append(score)
    return scores


def ranked_scores(question, query, sections, vectors):
    """Fuse dense cosine and BM25 rankings with reciprocal rank fusion."""
    query_norm = math.hypot(*query)

    def cosine(vector):
        denominator = query_norm * math.hypot(*vector)
        return (
            sum(x * y for x, y in zip(query, vector, strict=True)) / denominator
            if denominator
            else 0
        )

    dense_scores = [
        cosine(vector) for _, vector in zip(sections, vectors, strict=True)
    ]
    dense_order = sorted(
        range(len(sections)), key=lambda index: (-dense_scores[index], index)
    )
    dense_ranks = {index: rank for rank, index in enumerate(dense_order, start=1)}

    lexical_scores = bm25_scores(question, sections)
    lexical_order = sorted(
        (index for index, score in enumerate(lexical_scores) if score > 0),
        key=lambda index: (-lexical_scores[index], index),
    )
    lexical_ranks = {
        index: rank for rank, index in enumerate(lexical_order, start=1)
    }

    fused = []
    for index, section in enumerate(sections):
        score = 1 / (RRF_K + dense_ranks[index])
        if index in lexical_ranks:
            score += 1 / (RRF_K + lexical_ranks[index])
        fused.append((section, score, dense_scores[index], index))

    ranked = sorted(fused, key=lambda item: (-item[1], -item[2], item[3]))[:8]
    return [(section, score) for section, score, _, _ in ranked]


def rank_sections(question, query, sections, vectors):
    return [s for s, _ in ranked_scores(question, query, sections, vectors)]


def question_parts(question):
    pieces = re.split(
        r"(?<=[.!])\s+(?=(?:if|what|how|when|which|who|can|do|does|is|are|should)\b)",
        question.strip(),
        flags=re.IGNORECASE,
    )
    context = " ".join(pieces[:-1])
    condition = re.match(r"If\b[^,]+,", pieces[-1], re.IGNORECASE)
    parts = re.split(
        r"(?:,?\s+and\s+|\?\s+)(?=(?:who|what|which|when|where|how|can|do|does|is|are|should)\b)",
        pieces[-1],
        flags=re.IGNORECASE,
    )
    focused = []
    for part in parts:
        focus = part.strip().rstrip("?")
        if context and focus.lower() == "what should i do":
            focused.append("What should I do if " + context.rstrip(".!") + "?")
            continue
        text = focus + "?"
        if re.search(r"\b(it|them|that|this)\b", focus, re.IGNORECASE):
            shared = context or parts[0]
            if shared != part:
                text += " Context: " + shared
        if condition and not focus.startswith(condition[0]):
            text += " " + condition[0]
        focused.append(text)
    return focused


def calculations(question, sections):
    amounts = MONEY.findall(question)
    if len(amounts) != 1:
        return []
    currency, raw = amounts[0]
    currency = currency.upper()
    amount = Decimal(raw.replace(",", ""))

    def money(value):
        return currency + " " + format(value, ",.2f").rstrip("0").rstrip(".")

    facts = []
    for section in sections:
        text = section.body.replace("**", "")
        if re.search(
            r"\b(hotel|accommodation)\b", question, re.IGNORECASE
        ) and re.search(r"per night|nightly|a night", question, re.IGNORECASE):
            for label, unit, cap in re.findall(
                r"([^\n:]+): maximum " + CURRENCY + " " + AMOUNT + " per night", text
            ):
                if unit == currency:
                    limit = Decimal(cap.replace(",", ""))
                    relation = "within" if amount <= limit else "above"
                    facts.append(
                        f"{money(amount)} per night is {relation} the cited {label.lstrip('- ').lower()} limit of {money(limit)} per night."
                    )
        if re.search(r"\b(claim|expense|reimburse\w*)\b", question, re.IGNORECASE):
            for operator, unit, cap, approval in re.findall(
                r"Items (up to|above) "
                + CURRENCY
                + " "
                + AMOUNT
                + r": ([^\n.]+approval)",
                text,
            ):
                if unit == currency and (
                    (amount <= Decimal(cap.replace(",", ""))) == (operator == "up to")
                ):
                    facts.append(f"For the stated {money(amount)} claim: {approval}.")
        rule = re.search(
            r"costing more than "
            + CURRENCY
            + " "
            + AMOUNT
            + r".*?within (\d+) months.*?repay (\d+(?:\.\d+)?)%",
            text,
            re.DOTALL,
        )
        elapsed = re.search(
            r"\b(?:resign|leave)\b[^?.,]*?\b(\d+)\s+months?\s+after\s+(?:finishing|completing|completion)",
            question,
            re.IGNORECASE,
        )
        funded = re.search(
            r"\bcompany\b.{0,40}\b(?:paid|funded|covered)\b", question, re.IGNORECASE
        )
        if rule and elapsed and funded and currency == rule[1]:
            threshold = Decimal(rule[2].replace(",", ""))
            months, window, percent = int(elapsed[1]), int(rule[3]), Decimal(rule[4])
            if amount > threshold and months < window and 0 <= percent <= 100:
                with localcontext() as ctx:
                    ctx.prec = max(28, len(raw) + len(rule[4]) + 4)
                    owed = (amount * percent / 100).quantize(
                        Decimal(".01"), rounding=ROUND_HALF_UP
                    )
                facts.append(
                    f"Repayment is {money(owed)} ({percent}% of {money(amount)}): the stated cost exceeds {money(threshold)} and {months} months is within the cited {window}-month period."
                )
    return facts


def compose_answer(question, sections):
    lines = calculations(question, sections)
    for s in sections:
        body = re.sub(r"^-[ \t]*", "", s.body.replace("**", ""), flags=re.MULTILINE)
        lines.append(f"{s.title} (section {s.section}):\n{body}")
    return "\n\n".join(lines)
