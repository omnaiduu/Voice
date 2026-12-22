"""Background searches: start, change, stop, and hand over the answers.

Interrupting the bot's voice never touches a search; only an explicit CHANGE or STOP does. Every
search has its own number and its own asyncio task, so a cancelled search cannot deliver a late
answer: the task is gone, and its number is no longer running.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger

from .thinker import Answer, norm

MAX_RUNNING = 3

# solve(question, on_step) -> Answer
Solve = Callable[[str, Callable[[dict], None]], Awaitable[Answer]]


@dataclass
class Search:
    id: int
    question: str
    status: str = "running"  # running -> done | failed | cancelled
    answer: Answer | None = None
    replaces: int | None = None
    started: float = field(default_factory=time.monotonic)
    task: asyncio.Task | None = field(default=None, repr=False)


class SearchJobs:
    def __init__(self, solve: Solve, on_event: Callable[[dict], None] = lambda e: None):
        self._solve, self._on_event = solve, on_event
        self._all: dict[int, Search] = {}
        self._finished: list[Search] = []  # done or failed, not yet handed to the talker

    @property
    def running(self) -> list[Search]:
        return [s for s in self._all.values() if s.status == "running"]

    @property
    def has_results(self) -> bool:
        return bool(self._finished)

    def take_results(self) -> list[Search]:
        """Finished searches the talker has not seen yet, oldest first. Each is returned once."""
        out, self._finished = self._finished, []
        return out

    def start(self, question: str, replaces: int | None = None) -> Search | None:
        """Start a search. Returns None if it is already running, or too many are."""
        if any(norm(s.question) == norm(question) for s in self.running):
            return None
        if len(self.running) >= MAX_RUNNING:
            logger.warning(f"already {MAX_RUNNING} searches running, not starting: {question}")
            return None
        s = Search(id=len(self._all) + 1, question=question, replaces=replaces)
        self._all[s.id] = s
        self._emit(s)
        s.task = asyncio.create_task(self._run(s))
        return s

    def change(self, id: int, question: str) -> Search | None:
        """Cancel search `id` and search for the new, combined question instead."""
        self.stop(id)
        return self.start(question, replaces=id)

    def stop(self, id: int) -> None:
        s = self._all.get(id)
        if s is None or s.status != "running":
            return
        s.status = "cancelled"
        if s.task:
            s.task.cancel()
        self._emit(s)

    def stop_all(self) -> None:
        for s in self.running:
            self.stop(s.id)

    async def _run(self, s: Search) -> None:
        def on_step(step: dict) -> None:
            if s.status == "running":
                self._on_event({"type": "search_step", "id": s.id, **step})

        try:
            answer = await self._solve(s.question, on_step)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - the user must hear that it failed, not wait forever
            logger.error(f"search #{s.id} failed: {e!r}")
            answer = None
        if s.status != "running":
            return
        s.answer, s.status = answer, "done" if answer else "failed"
        self._finished.append(s)
        self._emit(s)

    def _emit(self, s: Search) -> None:
        e = {"type": "search", "id": s.id, "question": s.question, "status": s.status, "replaces": s.replaces}
        if s.answer:
            e |= {"answer": s.answer.answer, "found": s.answer.found, "quote": s.answer.quote,
                  "source": s.answer.source, "seconds": s.answer.seconds}
        self._on_event(e)
