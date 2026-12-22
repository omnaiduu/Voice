"""The talker's side of the conversation: what the model sees, and what its decision does.

No audio and no Pipecat here, so the voice bot, the text chat, the tests and the eval all run
exactly the same rules.
"""

from __future__ import annotations

from .jobs import Search, SearchJobs
from .structured import SYSTEM_PROMPT, reply_format

NOTE = "[note] "
MAX_HISTORY = 40  # messages shown to the model; older ones have scrolled away


def result_note(s: Search) -> str:
    a = s.answer
    if a is None:
        body = "The search failed because of a technical problem. Say so and offer to try again."
    elif not a.found:
        body = "The helper could not find a reliable answer. Say you could not find it; do not guess."
    else:
        body = f"Answer: {a.answer}."
        if a.quote:
            body += f' From the article "{a.source}": "{a.quote[:300]}"' if a.source else f' Found in: "{a.quote[:300]}"'
    return f'{NOTE}Search finished. Question: "{s.question}" {body}'


def running_note(running: list[Search]) -> str:
    if not running:
        return f"{NOTE}No search is running."
    return f"{NOTE}Searches running now, no answer yet: " + "; ".join(f'#{s.id} "{s.question}"' for s in running)


def build_request(history: list[dict], running: list[Search], untold: list[Search] = ()) -> tuple[list[dict], dict]:
    """What the model gets for its next reply. The live search status is added fresh each time and
    never kept in the history, where it would soon be out of date."""
    status = [running_note(running)]
    if untold:
        status.append(f"{NOTE}Tell the user now: the answer to " + " and ".join(f'"{s.question}"' for s in untold))
    body = [m for m in history if m["role"] != "system"][-MAX_HISTORY:]
    last = [body.pop()] if body and _is_user_speech(body[-1]) else []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in [*body, {"role": "user", "content": "\n".join(status)}, *last]:
        if messages[-1]["role"] == m["role"]:  # chat templates expect the roles to alternate
            messages[-1]["content"] += "\n" + m["content"]
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    return messages, reply_format([s.id for s in running])


class Talker:
    def __init__(self, jobs: SearchJobs):
        self.jobs = jobs
        self._untold: list[Search] = []  # given to the model, but the user has not heard a reply since

    @property
    def has_news(self) -> bool:
        return self.jobs.has_results or bool(self._untold)

    def add_results(self, history: list[dict]) -> None:
        """Write newly finished searches into the history, in place.

        If the user has just said something, the results go before it: they arrived first, and the
        model should answer the user's latest words, not the note.
        """
        new = self.jobs.take_results()
        self._untold += new
        at = len(history) - 1 if history and _is_user_speech(history[-1]) else len(history)
        history[at:at] = [{"role": "user", "content": result_note(s)} for s in new]

    def heard(self) -> None:
        """The user is hearing a reply that was made with every result so far in view."""
        self._untold.clear()

    def request(self, history: list[dict]) -> tuple[list[dict], dict]:
        """(messages, response_format) for the next reply."""
        return build_request(history, self.jobs.running, self._untold)

    def act(self, reply: dict) -> Search | None:
        """Carry out the talker's decision. Returns the search it started, if any."""
        action, query = reply.get("action"), (reply.get("query") or "").strip()
        running = self.jobs.running
        if action == "SEARCH" and query:
            return self.jobs.start(query)
        if action not in ("CHANGE", "STOP") or not running:
            # The search may have finished while the talker was replying. The correction still needs
            # answering, so it becomes a search of its own.
            return self.jobs.start(query) if action == "CHANGE" and query else None
        picked = reply.get("search")
        if action == "STOP":
            if len(running) > 1 and picked == "all":
                self.jobs.stop_all()
            else:
                self.jobs.stop(self._pick(picked, running).id)
            return None
        return self.jobs.change(self._pick(picked, running).id, query) if query else None

    @staticmethod
    def _pick(picked: str | None, running: list[Search]) -> Search:
        return next((s for s in running if str(s.id) == picked), running[-1])


def _is_user_speech(m: dict) -> bool:
    return m["role"] == "user" and not str(m["content"]).startswith(NOTE)
