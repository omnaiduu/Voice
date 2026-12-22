"""Search bookkeeping and the talker's rules, with a fake solver (no models, no audio)."""

import asyncio

from talker_voice.jobs import SearchJobs
from talker_voice.talker import NOTE, Talker
from talker_voice.thinker import Answer


class FakeSolver:
    """Each search waits until the test releases it."""

    def __init__(self):
        self.gates: dict[str, asyncio.Event] = {}
        self.cancelled: list[str] = []

    async def __call__(self, question, on_step):
        gate = self.gates[question] = asyncio.Event()
        on_step({"n": 1, "of": 1, "lookup": question})
        try:
            await gate.wait()
        except asyncio.CancelledError:
            self.cancelled.append(question)
            raise
        if "broken" in question:
            raise RuntimeError("search server is down")
        return Answer(answer=f"answer to {question}", found=True, quote="q", source="Article")

    async def finish(self, question):
        self.gates[question].set()
        await settle()


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def setup():
    solver, events = FakeSolver(), []
    jobs = SearchJobs(solver, events.append)
    return solver, events, jobs, Talker(jobs)


def user(text):
    return {"role": "user", "content": text}


def test_change_cancels_the_old_search_and_its_answer_never_arrives():
    async def run():
        solver, events, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "Who directed Jaws?"})
        await settle()
        new = talker.act({"action": "CHANGE", "query": "Who directed Jaws 2?"})
        await settle()
        assert solver.cancelled == ["Who directed Jaws?"]
        assert [s.question for s in jobs.running] == ["Who directed Jaws 2?"] and new.replaces == 1
        await solver.finish("Who directed Jaws?")
        assert jobs.take_results() == []
        await solver.finish("Who directed Jaws 2?")
        assert [s.id for s in jobs.take_results()] == [2]
        assert jobs.take_results() == []  # handed over once
        assert [(e["id"], e["status"]) for e in events if e["type"] == "search"] == [
            (1, "running"), (1, "cancelled"), (2, "running"), (2, "done")]

    asyncio.run(run())


def test_unrelated_question_runs_beside_the_first():
    async def run():
        solver, _, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "A?"})
        talker.act({"action": "SEARCH", "query": "B?"})
        await settle()
        await solver.finish("B?")
        await solver.finish("A?")
        assert [s.question for s in jobs.take_results()] == ["B?", "A?"] and solver.cancelled == []

    asyncio.run(run())


def test_chat_leaves_searches_alone_and_same_question_is_not_searched_twice():
    async def run():
        solver, _, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "Who directed Jaws?"})
        await settle()
        talker.act({"action": "CHAT", "query": ""})
        assert talker.act({"action": "SEARCH", "query": "who directed jaws"}) is None
        assert len(jobs.running) == 1 and solver.cancelled == []

    asyncio.run(run())


def test_stop_and_change_pick_the_named_search():
    async def run():
        _, _, jobs, talker = setup()
        for q in ("A?", "B?", "C?"):
            talker.act({"action": "SEARCH", "query": q})
        await settle()
        talker.act({"action": "STOP", "search": "2", "query": ""})
        assert [s.question for s in jobs.running] == ["A?", "C?"]
        talker.act({"action": "CHANGE", "search": "1", "query": "A2?"})
        assert [s.question for s in jobs.running] == ["C?", "A2?"]
        talker.act({"action": "STOP", "search": "all", "query": ""})
        assert jobs.running == []

    asyncio.run(run())


def test_change_after_the_search_already_finished_still_gets_searched():
    async def run():
        solver, _, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "A?"})
        await settle()
        await solver.finish("A?")
        talker.act({"action": "CHANGE", "query": "A in 1982?"})
        assert [s.question for s in jobs.running] == ["A in 1982?"]

    asyncio.run(run())


def test_result_goes_before_what_the_user_just_said():
    async def run():
        solver, _, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "A?"})
        await settle()
        await solver.finish("A?")
        history = [user("find A"), {"role": "assistant", "content": "Checking."}, user("I'm so hungry")]
        talker.add_results(history)
        assert [m["content"][:len(NOTE)] == NOTE for m in history] == [False, False, True, False]
        messages, fmt = talker.request(history)
        assert messages[-1]["content"].endswith("I'm so hungry")
        assert "Tell the user now" in messages[-1]["content"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert len(fmt["json_schema"]["schema"]["anyOf"]) == 2  # nothing is running: only CHAT and SEARCH

    asyncio.run(run())


def test_result_is_announced_again_until_the_user_hears_a_reply():
    async def run():
        solver, _, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "A?"})
        await settle()
        assert not talker.has_news
        await solver.finish("A?")
        history = [user("find A"), {"role": "assistant", "content": "Checking."}]
        talker.add_results(history)
        assert talker.has_news  # the reply was cut off before any sound came out
        talker.add_results(history)
        assert sum(NOTE in m["content"] for m in history) == 1  # but it is in the history only once
        talker.heard()
        assert not talker.has_news and "Tell the user now" not in talker.request(history)[0][-1]["content"]

    asyncio.run(run())


def test_failed_search_is_reported_not_swallowed():
    async def run():
        solver, events, jobs, talker = setup()
        talker.act({"action": "SEARCH", "query": "broken?"})
        await settle()
        await solver.finish("broken?")
        history = []
        talker.add_results(history)
        assert "failed" in history[0]["content"] and events[-1]["status"] == "failed"

    asyncio.run(run())
