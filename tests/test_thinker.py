"""The thinker's procedure with a scripted model and a tiny fake search."""

import asyncio
import json

from talker_voice.thinker import Passage, Thinker, parse_json, shape_problem

DOCS = [
    Passage(0, "c0", "Jaws (film)", "", "Jaws is a 1975 film directed by Steven Spielberg."),
    Passage(1, "c1", "Jaws (film)", "Cast", "Roy Scheider plays the police chief."),
    Passage(2, "c2", "Steven Spielberg", "", "Steven Spielberg was born in Cincinnati, Ohio."),
    Passage(3, "c3", "Jaws 2", "", "Jaws 2 was directed by Jeannot Szwarc, who was born in Paris."),
]


class FakeSearch:
    def __init__(self):
        self.queries = []

    async def search(self, query, k, exact_terms):
        self.queries.append(query)
        words = set(query.lower().replace("?", "").split())
        return sorted(DOCS, key=lambda p: -len(words & set(f"{p.title} {p.text}".lower().split())))[:2]

    async def around(self, passages):
        return [d for d in DOCS if any(abs(d.idx - p.idx) <= 1 and d.title == p.title for p in passages)]


def solve(question, replies):
    """`replies` are the model's answers in order; a dict is sent as JSON."""
    left, prompts, steps, search = list(replies), [], [], FakeSearch()

    async def ask(messages, max_tokens):
        prompts.append(messages[-1]["content"])
        r = left.pop(0)
        return r if isinstance(r, str) else json.dumps(r)

    a = asyncio.run(Thinker(ask, search).solve(question, steps.append))
    assert left == [], "the model was asked fewer times than expected"
    return a, search, steps, prompts


def test_direct_question_takes_two_model_calls():
    a, search, steps, _ = solve("Who directed Jaws?", [
        {"steps": ["Who directed Jaws?"], "exact_terms": ["Jaws"]},
        {"quote": "Jaws is a 1975 film directed by Steven Spielberg.", "answer": "Steven Spielberg"},
    ])
    assert (a.answer, a.found, a.source) == ("Steven Spielberg", True, "Jaws (film)")
    assert search.queries == ["Who directed Jaws?"]
    assert steps[-1]["found"] == "Steven Spielberg"


def test_second_lookup_uses_the_first_answer():
    a, search, steps, _ = solve("Where was the director of Jaws born?", [
        {"steps": ["Who directed Jaws?", "Where was #1 born?"], "exact_terms": ["Jaws"]},
        {"quote": "", "answer": "Steven Spielberg"},
        {"quote": "Steven Spielberg was born in Cincinnati, Ohio.", "answer": "Cincinnati"},
        {"quote": "Steven Spielberg was born in Cincinnati, Ohio.", "answer": "Cincinnati", "sources": ["c2"]},
    ])
    assert a.answer == "Cincinnati" and a.found and a.source == "Steven Spielberg"
    assert search.queries[1] == "Where was Steven Spielberg born?"
    assert [s["n"] for s in steps] == [1, 1, 2, 2] and steps[0]["of"] == 2


def test_invented_answer_is_retried_then_reported_as_not_found():
    a, search, _, _ = solve("Who directed Jaws?", [
        {"steps": ["Who directed Jaws?"], "exact_terms": []},
        {"quote": "", "answer": "George Lucas"},
        {"quote": "", "answer": "George Lucas"},
    ])
    assert not a.found and len(search.queries) == 2


def test_stepping_stone_is_not_accepted_as_the_final_answer():
    a, _, _, prompts = solve("Where was the director of Jaws born?", [
        {"steps": ["Who directed Jaws?", "Where was #1 born?"], "exact_terms": ["Jaws"]},
        {"quote": "", "answer": "Steven Spielberg"},
        {"quote": "", "answer": "Cincinnati"},
        {"quote": "", "answer": "Steven Spielberg"},
        {"quote": "", "answer": "Cincinnati"},
    ])
    assert a.answer == "Cincinnati" and "only an intermediate fact" in prompts[-1]


def test_dead_end_goes_back_and_asks_the_earlier_step_again():
    a, search, _, prompts = solve("Where was the director of Jaws born?", [
        {"steps": ["Who directed Jaws?", "Where was #1 born?"], "exact_terms": ["Jaws"]},
        {"quote": "", "answer": "1975"},  # wrong, but it is in the passage
        {"quote": "", "answer": "unknown"},
        {"quote": "", "answer": "unknown"},
        {"quote": "", "answer": "Steven Spielberg"},  # asked again: not "1975"
        {"quote": "", "answer": "Cincinnati"},
        {"quote": "", "answer": "Cincinnati"},
    ])
    assert a.answer == "Cincinnati"
    assert any('The answer is not "1975"' in p for p in prompts)


def test_cancelling_stops_mid_search():
    async def run():
        asked = 0

        async def ask(messages, max_tokens):
            nonlocal asked
            asked += 1
            await asyncio.sleep(10)

        task = asyncio.create_task(Thinker(ask, FakeSearch()).solve("Who directed Jaws?"))
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() and asked == 1

    asyncio.run(run())


def test_helpers():
    assert parse_json('Sure! ```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert parse_json("no json here") is None
    assert shape_problem("Is Jaws older than Alien?", "Jaws")
    assert not shape_problem("Which is older, Jaws or Alien?", "Jaws")
