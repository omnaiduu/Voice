"""The thinker: answers one factual question by searching Wikipedia in small steps.

The model (a small Gemma) never drives. Plain code runs a fixed procedure and asks the model
one narrow question at a time:

    PLAN    split the question into 1-3 lookups ("Who directed Jaws?" -> "Where was #1 born?")
    SEARCH  hybrid search for the current lookup, with earlier answers filled in
    READ    copy the answer, and the sentence it came from, out of the passages
    CHECK   code verifies the answer really is in those passages; if not, read wider or go back a step
    FINAL   combine the facts, then check the answer has the shape the question asked for

A one-lookup plan skips FINAL. This is an async port of the best pipeline from
https://github.com/omnaiduu/RAG (router "R" over chain "C1v5"); the prompts are unchanged because
that is what was measured there. Being async, a search stops mid-step when its task is cancelled.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import aiohttp

MAX_STEPS = 3
GIVE_UP = re.compile(
    r"\b(unknown|not found|no information|n/?a|none|could not|cannot|"
    r"not (?:mentioned|available|specified|provided))\b", re.I)
ANAPHOR = re.compile(r"\b(that|this|these|those|it|its|he|she|his|her|they|their|the same)\b", re.I)
YESNO_Q = re.compile(r"^\s*(is|was|were|are|did|do|does|has|have|had|can|could|will|would)\b", re.I)
# "Who was born earlier, X or Y?" / "Which of X and Y is older?": a choice between named options
CHOICE_Q = re.compile(r"^\s*which of\b|^\s*(who|which)\b[^?]*,[^,?]*\bor\b[^,?]*\?\s*$", re.I)

PLAN = (
    "Break the question into the smallest lookup steps, in order (1 to 3 steps). Write each step as a short "
    "question. If a step needs the answer of an earlier step, write #1 (or #2) in its place.\n"
    "Rules: start from the most specific name or clue in the question. Every step must say what it is about: "
    "copy the name from the question or use #1. Never write a vague step like \"that character\" or "
    "\"the description\".\n"
    'Example: "What is the capital of the country where Messi was born?" -> '
    '{"steps": ["Where was Messi born?", "What is the capital of #1?"], "exact_terms": ["Messi"]}\n'
    'Example: "According to the Inception article, who played the dream thief, and where was that actor born?" -> '
    '{"steps": ["Who played the dream thief in Inception?", "Where was #1 born?"], "exact_terms": ["Inception"]}\n'
    'Example: "Which is taller, the Eiffel Tower or Big Ben?" -> '
    '{"steps": ["How tall is the Eiffel Tower?", "How tall is Big Ben?"], "exact_terms": ["Eiffel Tower", "Big Ben"]}\n'
    "exact_terms: names or titles copied exactly from the question.\n"
    "Reply with only JSON.\n\nQUESTION: {q}")

STEP = (
    "Answer the sub-question using only the passages. Reply with only JSON:\n"
    '{{"quote": "<copy the one sentence from the passages that contains the answer>", '
    '"answer": "<shortest answer, copied word for word from that sentence>"}}\n'
    'If the passages do not contain it, use "answer": "unknown".{note}\n\n'
    "SUB-QUESTION: {q}\n\nPASSAGES:\n{p}")

FINAL = (
    "Answer the question using the facts and passages. Reply with only JSON:\n"
    '{{"quote": "<the sentence or fact the answer comes from>", '
    '"reasoning": "<one short sentence: the facts you use; if the question compares, write both values>", '
    '"answer": "<shortest possible answer: a name, date, number or few words>", "sources": ["<passage ids>"]}}\n'
    'If the answer is not there, use "answer": "unknown".{note}\n\n'
    "QUESTION: {q}\n\nFACTS FOUND:\n{f}\n\nPASSAGES:\n{p}")

SHAPE = (
    "Answer the question from the facts. First write the values you compare, then the answer.\n"
    'Reply with only JSON: {{"reasoning": "<one short sentence>", "answer": "<the answer>"}}\n'
    "Note: {problem}\n\nQUESTION: {q}\n\nFACTS FOUND:\n{f}")


@dataclass(frozen=True)
class Passage:
    idx: int  # position in the index: idx-1 and idx+1 are the passages before and after it
    id: str
    title: str
    section: str
    text: str

    def header(self) -> str:
        return f"{self.title} ({self.section})" if self.section else self.title

    def show(self, max_words: int) -> str:
        words = self.text.split()
        return f"[{self.id}] {self.header()}: " + " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


@dataclass
class Answer:
    answer: str
    found: bool  # False when the search ended without an answer it could find in the passages
    quote: str = ""
    source: str = ""  # title of the article the quote is from
    steps: list[tuple[str, str]] = field(default_factory=list)  # (lookup, what it found)
    seconds: float = 0.0


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def parse_json(text: str) -> dict | None:
    """The first JSON object in a model reply; tolerates code fences and trailing commas."""
    text = re.sub(r",\s*([}\]])", r"\1", re.sub(r"```(?:json)?", "", text))
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None


def shape_problem(question: str, answer: str) -> str:
    """Does the answer have the form the question asks for? Returns what is wrong, or ""."""
    a = norm(answer)
    if YESNO_Q.search(question) and not CHOICE_Q.search(question):
        return "" if a in {"yes", "no"} else 'This is a yes/no question: the answer must be "yes" or "no".'
    if CHOICE_Q.search(question) and a and a not in norm(question):
        return ("The question asks you to choose one of the options it names: "
                "answer with that option, copied from the question.")
    return ""


class ModelClient:
    """Chat calls to an OpenAI-compatible server (the same vLLM that runs the talker)."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str, model: str, extra: dict | None = None):
        self._s, self._url, self._model = session, base_url.rstrip("/") + "/chat/completions", model
        self._extra = extra or {}

    async def __call__(self, messages: list[dict], max_tokens: int) -> str:
        body = {"model": self._model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, **self._extra}
        async with self._s.post(self._url, json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"thinker model HTTP {r.status}: {(await r.text())[:200]}")
            return (await r.json())["choices"][0]["message"]["content"] or ""


class SearchClient:
    """The Wikipedia search sidecar (sidecars/search_server.py)."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str):
        self._s, self._url = session, base_url.rstrip("/")

    async def _post(self, path: str, body: dict) -> list[Passage]:
        async with self._s.post(self._url + path, json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"search HTTP {r.status}: {(await r.text())[:200]}")
            return [Passage(**p) for p in (await r.json())["passages"]]

    async def search(self, query: str, k: int, exact_terms: list[str]) -> list[Passage]:
        return await self._post("/search", {"query": query, "k": k, "exact_terms": exact_terms})

    async def around(self, passages: list[Passage]) -> list[Passage]:
        """These passages plus the ones just before and after each, from the same article."""
        return await self._post("/around", {"idx": [p.idx for p in passages]})


OnStep = Callable[[dict], None]


class Thinker:
    def __init__(self, ask: Callable[[list[dict], int], Awaitable[str]], search: SearchClient):
        self._ask, self._search = ask, search

    async def solve(self, question: str, on_step: OnStep = lambda e: None) -> Answer:
        """`on_step` gets {"n", "of", "lookup"} when a lookup starts, plus "found" when it ends."""
        return await _Run(self._ask, self._search, question, on_step).go()


class _Run:
    """State of one question being answered."""

    def __init__(self, ask, search, question: str, on_step: OnStep):
        self._ask, self._search, self.question, self._on_step = ask, search, question, on_step
        self.kept: list[Passage] = []  # every passage read so far, in order
        self.exact: list[str] = []
        self.steps: list[str] = []

    async def go(self) -> Answer:
        t0 = time.monotonic()
        plan = await self._json(PLAN.replace("{q}", self.question), 200)
        self.steps = [s for s in plan.get("steps") or [] if isinstance(s, str) and s.strip()][:MAX_STEPS]
        self.exact = [t for t in plan.get("exact_terms") or [] if isinstance(t, str) and t.strip()][:3]
        if len(self.steps) <= 1:  # a direct question: one search with the question itself, no final step
            self.steps, self.exact = [self.question], []
            ans, quote, ok = await self._lookup(0, self.question, [])
            facts = [(self.question, ans, quote)]
        else:
            facts = await self._chain()
            ans, quote, ok = await self._final(facts)
        ans = await self._fix_shape(ans, facts)
        return Answer(
            answer=ans,
            found=ok and not GIVE_UP.search(ans),
            quote=quote,
            source=self._source_of(quote, ans),
            steps=[(q, a) for q, a, _ in facts],
            seconds=round(time.monotonic() - t0, 2),
        )

    # ---- the steps ----------------------------------------------------------
    async def _chain(self) -> list[tuple[str, str, str]]:
        facts: list[tuple[str, str, str]] = []  # (lookup, answer, quote)
        self._inputs: set[str] = set()  # answers that were only a stepping stone to a later lookup
        went_back = False
        while len(facts) < len(self.steps):
            n = len(facts)
            q, used = self._fill(n, facts)
            ans, quote, ok = await self._lookup(n, q, self._terms(q, used))
            if not ok and not went_back and n > 0 and facts[-1][1] in used:
                # The earlier answer led nowhere, so it was probably wrong. Ask that step once more
                # for a different answer, then retry this one.
                went_back = True
                pq, pused = self._fill(n - 1, facts[:-1])
                pans, pquote, pok = await self._lookup(n - 1, pq, self._terms(pq, pused), avoid=facts[-1][1])
                if pok:
                    facts[-1] = (pq, pans, pquote)
                    continue
            self._inputs |= used
            facts.append((q, ans, quote))
        return facts

    async def _lookup(self, n: int, q: str, terms: list[str], avoid: str = "") -> tuple[str, str, bool]:
        """Search, read, check. If the answer is not in the passages, read wider once."""
        self._on_step({"n": n + 1, "of": len(self.steps), "lookup": q})
        note = f'\nThe answer is not "{avoid}" (that led nowhere): give a different one that fits.' if avoid else ""
        first = passages = await self._search.search(q, 8 if avoid else 5, terms)
        ans = quote = ""
        ok = False
        for attempt in (0, 1):
            if attempt == 1:  # neighbours of the best hits, then the top of a wider search
                wide = await self._search.search(f"{q} {self.question}", 5, terms)
                passages = await self._search.around(first[:3])
                passages += [p for p in wide if p not in passages][: max(0, 10 - len(passages))]
            self.kept += [p for p in passages if p not in self.kept]
            obj = await self._json(STEP.format(q=q, note=note, p=self._show(passages, 140)), 160)
            ans, quote = str(obj.get("answer") or "unknown"), str(obj.get("quote") or "")
            ok = self._grounded(ans, passages) and not (avoid and norm(ans) == norm(avoid))
            if ok:
                break
        self._on_step({"n": n + 1, "of": len(self.steps), "lookup": q, "found": ans if ok else None})
        return ans, quote, ok

    async def _final(self, facts) -> tuple[str, str, bool]:
        facts_txt = "\n".join(f"- {q} -> {a}" + (f' (from: "{qt[:200]}")' if qt else "") for q, a, qt in facts)
        note, ans, quote, ok = "", "unknown", "", False
        for attempt in (0, 1):
            obj = await self._json(
                FINAL.format(q=self.question, f=facts_txt, p=self._show(self.kept[-10:], 90), note=note), 220)
            ans, quote = str(obj.get("answer") or "unknown"), str(obj.get("quote") or "")
            ok = self._grounded(ans, self.kept, facts_txt + " " + self.question)
            if norm(ans) in {norm(a) for a in self._inputs} and attempt == 0:
                note = (f'\nNote: "{ans}" is only an intermediate fact (the answer to an earlier step), '
                        "not what the question asks for.")
            elif not ok and attempt == 0:
                note = "\nNote: your last answer was not found in the facts or passages. Copy it from them."
            else:
                break
        return ans, quote, ok

    async def _fix_shape(self, ans: str, facts) -> str:
        problem = shape_problem(self.question, ans)
        if not problem:
            return ans
        facts_txt = "\n".join(f"- {q} -> {a}" for q, a, _ in facts)
        obj = await self._json(SHAPE.format(problem=problem, q=self.question, f=facts_txt), 160)
        fixed = str(obj.get("answer") or "")
        return fixed if fixed and not shape_problem(self.question, fixed) else ans

    # ---- helpers ------------------------------------------------------------
    def _fill(self, n: int, facts) -> tuple[str, set[str]]:
        """Lookup n with #1/#2 replaced by earlier answers, and the answers it used."""
        step = self.steps[n]
        known = ["" if GIVE_UP.search(a) else a for _, a, _ in facts]
        refs = [int(m) for m in re.findall(r"#(\d)", step)]
        if any(not (0 < r <= len(known)) or not known[r - 1] for r in refs):
            return self.question, set()  # an earlier lookup failed: search with the whole question
        q = re.sub(r"#(\d)", lambda m: known[int(m.group(1)) - 1], step)
        used = {known[r - 1] for r in refs}
        if known and not refs and known[-1] and ANAPHOR.search(step):
            q = f"{step} ({known[-1]})"  # "that series" -> keep the name found just before
            used.add(known[-1])
        if not used and self.exact and not any(t.lower() in q.lower() for t in self.exact):
            q = f"{q} ({'; '.join(self.exact)})"  # anchor a lookup that names nothing from the question
        return q, used

    def _terms(self, q: str, used: set[str]) -> list[str]:
        return [t for t in [*used, *self.exact] if t and t.lower() in q.lower()][:3]

    @staticmethod
    def _show(passages: list[Passage], max_words: int) -> str:
        return "\n".join(p.show(max_words) for p in passages) or "(no results)"

    @staticmethod
    def _grounded(answer: str, passages: list[Passage], extra: str = "") -> bool:
        a = norm(answer)
        if not a or GIVE_UP.search(answer):
            return False
        return a in norm(extra) or any(a in norm(f"{p.header()}: {p.text}") for p in passages)

    def _source_of(self, quote: str, answer: str) -> str:
        for needle in (norm(quote), norm(answer)):
            for p in reversed(self.kept):
                if needle and needle in norm(p.text):
                    return p.title
        return ""

    async def _json(self, prompt: str, max_tokens: int) -> dict:
        messages = [{"role": "user", "content": prompt}]
        text = await self._ask(messages, max_tokens)
        obj = parse_json(text)
        if obj is None:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "That was not valid JSON. Reply with only the JSON object."}]
            obj = parse_json(await self._ask(messages, max_tokens))
        return obj or {}
