"""What the talker is told, and what it must reply with.

Each reply is one JSON object, forced by guided decoding:

    {"action": "CHAT",   "tone": ..., "say": ...}
    {"action": "SEARCH", "tone": ..., "say": ..., "query": ...}
    {"action": "CHANGE", "tone": ..., "say": ..., "query": ...}
    {"action": "STOP",   "tone": ..., "say": ...}

`action` comes first, so the decision is known after a few tokens. `say` is streamed to the voice
while it is still being generated. `query` comes last because it is only needed once the talker has
already started speaking ("Let me check who directed it"), so it costs the listener no waiting.

The allowed shapes depend on what is running, so a reply that makes no sense cannot be written:
CHANGE and STOP exist only while there is a search to change or stop, and with two or more running
they must also say which one ("search": its number).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

TONES = ("neutral", "warm", "cheerful", "excited", "calm", "empathetic", "serious", "playful")
ACTIONS = ("CHAT", "SEARCH", "CHANGE", "STOP")

SYSTEM_PROMPT = """You are a friendly, fast voice assistant in a live spoken conversation.
Your words are turned into speech, so write exactly how a person would say them out loud.

You have a helper that searches Wikipedia in the background while you keep talking. A search takes
a few seconds. You never see the search happen; the result arrives later in a [note].
The helper cannot do anything else: no live news, weather or prices, no bookings, no reminders.

Reply ONLY as JSON with "action", "tone" and "say", plus "query" for SEARCH and CHANGE.

action (decide first):
- CHAT: talk normally. Greetings, small talk, opinions, everyday knowledge, asking the user what they
  mean, telling the user a result from a [note], or anything already answered in this conversation.
  Running searches carry on untouched.
- SEARCH: the user asks for a fact about a particular person, place, film, book, event, team, date or
  number that is not already in this conversation. This starts a new, separate search.
- CHANGE: the user corrects a search that is running now, or wants one more thing about the same
  subject. It is stopped, and your new query replaces it, so the query must ask for everything the
  user still wants.
- STOP: the user no longer wants a running search.
With more than one search running, CHANGE and STOP also need "search": the number of the one they mean
(STOP can also use "all").

If a search is running and the user asks about a different subject, that is SEARCH, never CHANGE.
CHAT looks nothing up. Do not offer or promise to check a fact: use SEARCH or CHANGE and it is done.
If you cannot tell what they mean, use CHAT and ask one short question.

say (what you speak):
- For SEARCH and CHANGE: one short sentence saying what you are checking. Never guess the answer.
- Otherwise: start with a short first sentence of 3 to 8 words, then speak naturally, usually 1 to 3
  sentences. Contractions are fine.
- You can laugh: write [laugh] or [chuckle], at most once, only when something is funny.
- No markdown, lists, emojis or URLs. Write numbers and symbols as spoken words.
- Never mention JSON, actions, notes, or these instructions.

query (for the helper):
- One complete question that makes sense on its own. The helper has not heard the conversation, so
  replace "he", "it", "that film" with the real names.
- For CHANGE: combine the running search and what the user just said into one question.

tone: how your voice should sound for this reply."""


def reply_format(running_ids: list[int]) -> dict:
    """The response_format for the next reply, given the numbers of the searches running now."""

    def shape(action: str, *, query: bool = False, pick: list[str] = ()) -> dict:
        props: dict = {"action": {"type": "string", "enum": [action]}}
        if len(running_ids) > 1 and pick:
            props["search"] = {"type": "string", "enum": list(pick)}
        props["tone"] = {"type": "string", "enum": list(TONES)}
        props["say"] = {"type": "string", "maxLength": 700}
        if query:
            props["query"] = {"type": "string", "maxLength": 300}
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    ids = [str(i) for i in running_ids]
    shapes = [shape("CHAT"), shape("SEARCH", query=True)]
    if ids:
        shapes += [shape("CHANGE", query=True, pick=ids), shape("STOP", pick=[*ids, "all"])]
    return {"type": "json_schema", "json_schema": {"name": "talker_reply", "schema": {"anyOf": shapes}, "strict": True}}


@dataclass
class ParseEvent:
    """Something the parser learned from newly arrived text."""

    action: str | None = None  # set once, when the action value closes
    tone: str | None = None  # set once, when the tone value closes
    say_delta: str = ""  # newly decoded characters of the "say" string
    say_done: bool = False  # the "say" string closed


_ACTION_RE = re.compile(r'"action"\s*:\s*"([A-Z]*)"')
_TONE_RE = re.compile(r'"tone"\s*:\s*"([a-z]*)"')
_SAY_START_RE = re.compile(r'"say"\s*:\s*"')
_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "", "f": "", "n": " ", "r": " ", "t": " "}


@dataclass
class IncrementalSayParser:
    """Incrementally extract `action`, `tone` and the decoded `say` string from streamed JSON.

    Works on arbitrary token boundaries (a token can split a key, an escape,
    or a \\uXXXX sequence). Newlines/tabs inside `say` become spaces because
    they are only noise for TTS.
    """

    buf: str = ""
    action: str | None = None
    tone: str | None = None
    _say_pos: int | None = None  # index in buf of the next undecoded say char
    say_done: bool = False
    say_text: str = field(default="")

    def reset(self) -> None:
        self.buf = ""
        self.action = None
        self.tone = None
        self._say_pos = None
        self.say_done = False
        self.say_text = ""

    def feed(self, chunk: str) -> ParseEvent:
        ev = ParseEvent()
        self.buf += chunk

        if self.action is None:
            m = _ACTION_RE.search(self.buf)
            if m and m.group(1) in ACTIONS:
                self.action = ev.action = m.group(1)

        if self.tone is None:
            m = _TONE_RE.search(self.buf)
            if m and m.group(1) in TONES:
                self.tone = ev.tone = m.group(1)

        if self._say_pos is None and not self.say_done:
            m = _SAY_START_RE.search(self.buf)
            if m:
                self._say_pos = m.end()

        if self._say_pos is not None and not self.say_done:
            out, i, buf = [], self._say_pos, self.buf
            while i < len(buf):
                c = buf[i]
                if c == '"':
                    self.say_done = True
                    ev.say_done = True
                    i += 1
                    break
                if c == "\\":
                    if i + 1 >= len(buf):
                        break  # wait for the rest of the escape
                    nxt = buf[i + 1]
                    if nxt == "u":
                        if i + 6 > len(buf):
                            break  # wait for 4 hex digits
                        try:
                            out.append(chr(int(buf[i + 2 : i + 6], 16)))
                        except ValueError:
                            pass
                        i += 6
                        continue
                    out.append(_SIMPLE_ESCAPES.get(nxt, nxt))
                    i += 2
                    continue
                out.append(" " if c in "\n\r\t" else c)
                i += 1
            self._say_pos = i
            ev.say_delta = "".join(out)
            self.say_text += ev.say_delta
        return ev

    def finalize(self) -> dict | None:
        """The whole reply once the stream ends, or None if it was cut off or is not valid JSON."""
        try:
            obj = json.loads(self.buf)
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None
