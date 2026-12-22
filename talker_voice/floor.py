"""Who has the floor: may the bot start talking by itself right now?

Two things make the bot speak without being spoken to: a search result came in, or a search is
taking long and the line has gone quiet. Both wait until nobody is talking and nothing is about to
be said. This class only tracks that; the bot asks it what to do a few times a second.
"""

from __future__ import annotations

SETTLE = 0.4  # after someone stops talking, wait this long before announcing a result
REPLY_WAIT = 4.0  # after the user stops, a reply should start by now; if not, nothing was heard
SPEECH_WAIT = 6.0  # after a reply is written, speech should start by now; if not, there was nothing to say
QUIET = 7.0  # silence during a search before saying it is still going
MAX_FILLERS = 2  # per stretch of searching


class Floor:
    def __init__(self, now: float):
        self.user_speaking = False
        self.bot_speaking = False
        self._busy_until = 0.0  # a reply is being prepared; a deadline, so a lost event cannot block us
        self._last_sound = now
        self._fillers = 0

    def user_started(self, now: float) -> None:
        self.user_speaking, self._last_sound = True, now

    def user_stopped(self, now: float) -> None:
        self.user_speaking, self._last_sound = False, now
        self._busy_until = now + REPLY_WAIT

    def reply_started(self, now: float) -> None:
        self._busy_until = now + SPEECH_WAIT

    def bot_started(self, now: float) -> None:
        self.bot_speaking, self._last_sound = True, now
        self._busy_until = 0.0

    def bot_stopped(self, now: float) -> None:
        self.bot_speaking, self._last_sound = False, now

    def interrupted(self, now: float) -> None:
        self.bot_speaking, self._busy_until, self._last_sound = False, 0.0, now

    def next_move(self, now: float, *, has_news: bool, searching: bool) -> str | None:
        """ "announce" a finished search, "filler" (say it is still going), or None."""
        if not searching:
            self._fillers = 0
        if self.user_speaking or self.bot_speaking or now < self._busy_until:
            return None
        quiet = now - self._last_sound
        if has_news and quiet >= SETTLE:
            self._busy_until = now + SPEECH_WAIT
            return "announce"
        if searching and quiet >= QUIET and self._fillers < MAX_FILLERS:
            self._fillers += 1
            self._last_sound = now
            self._busy_until = now + 1.0
            return "filler"
        return None
