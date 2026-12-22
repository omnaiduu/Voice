"""Pipecat services that call the local sidecars and the talker's JSON stream."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncGenerator

import numpy as np

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    SystemFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

from .structured import IncrementalSayParser
from .talker import Talker


class ParakeetSTT(SegmentedSTTService):
    """Sends each finished user utterance (16 kHz PCM16) to the Parakeet sidecar."""

    def __init__(self, *, url: str, on_result=None, **kwargs):
        super().__init__(**kwargs)
        self._url = url
        self._session: aiohttp.ClientSession | None = None
        self._on_result = on_result  # callback(text, ms) for the UI

    @property
    def wants_wav_segments(self) -> bool:
        return False  # raw PCM16

    @property
    def segment_sample_rate(self) -> int:
        return 16000

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._session is None:
            self._session = aiohttp.ClientSession()
        t0 = time.perf_counter()
        try:
            async with self._session.post(self._url, data=audio) as resp:
                data = await resp.json()
        except Exception as e:  # noqa: BLE001
            yield ErrorFrame(error=f"ASR failed: {e}")
            return
        text = (data.get("text") or "").strip()
        if self._on_result:
            await self._on_result(text, (time.perf_counter() - t0) * 1000)
        if text:
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601())

    async def cleanup(self):
        await super().cleanup()
        if self._session:
            await self._session.close()


class SidecarTTS(TTSService):
    """One HTTP request per sentence to a local TTS sidecar (Kokoro or Qwen3-TTS).

    All sidecars share one contract: POST {text, voice, speed, tone} -> PCM16 24 kHz.
    `tone` is set per reply by the talker (via SayExtractor) before speech starts.
    """

    def __init__(self, *, url: str, voice: str | None, speed: float = 1.0, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=24000, **kwargs)
        self._url = url
        self._voice = voice
        self._speed = speed
        self.tone = "neutral"
        self._session: aiohttp.ClientSession | None = None

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not text.strip():
            return
        if self._session is None:
            self._session = aiohttp.ClientSession()
        try:
            await self.start_tts_usage_metrics(text)
            payload = {"text": text, "voice": self._voice, "speed": self._speed, "tone": self.tone}
            async with self._session.post(self._url, json=payload) as resp:
                leftover = b""
                async for chunk in resp.content.iter_any():
                    await self.stop_ttfb_metrics()
                    chunk = leftover + chunk
                    cut = len(chunk) - (len(chunk) % 2)  # keep whole int16 samples
                    leftover = chunk[cut:]
                    if cut:
                        yield TTSAudioRawFrame(
                            audio=chunk[:cut], sample_rate=24000, num_channels=1, context_id=context_id
                        )
        except Exception as e:  # noqa: BLE001
            yield ErrorFrame(error=f"TTS failed: {e}")
        finally:
            await self.stop_ttfb_metrics()

    async def cleanup(self):
        await super().cleanup()
        if self._session:
            await self._session.close()


class TalkerLLM(OpenAILLMService):
    """The talker model. For every reply it adds finished search results to the conversation, tells
    the model which searches are running, and allows only the actions that make sense right now."""

    def __init__(self, *, talker: Talker, **kwargs):
        super().__init__(**kwargs)
        self._talker = talker
        self._format: dict | None = None

    async def _process_context(self, context: LLMContext):
        history = list(context.get_messages())
        self._talker.add_results(history)
        context.set_messages(history)
        messages, self._format = self._talker.request(history)
        await super()._process_context(LLMContext(messages))

    def build_chat_completion_params(self, params_from_context) -> dict:
        return super().build_chat_completion_params(params_from_context) | {"response_format": self._format}


class SayExtractor(FrameProcessor):
    """Sits between the LLM and TTS.

    Consumes the talker's streamed JSON tokens and forwards ONLY the decoded
    `say` text (as LLMTextFrames) so TTS can start on the first sentence while
    the JSON is still being generated.

    `on_done(reply, say, raw)` is called when a reply is complete. An interrupted
    reply never gets there, so a half-made decision is never carried out: the
    user's next words are answered with the whole conversation in view instead.
    """

    def __init__(self, *, on_action=None, on_tone=None, on_first_say=None, on_done=None, **kwargs):
        super().__init__(**kwargs)
        self._p = IncrementalSayParser()
        self._on_action = on_action
        self._on_tone = on_tone
        self._on_first_say = on_first_say
        self._on_done = on_done
        self._said_any = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._p.reset()
            self._said_any = False
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMTextFrame):
            ev = self._p.feed(frame.text)
            if ev.action and self._on_action:
                await self._on_action(ev.action)
            if ev.tone and self._on_tone:
                await self._on_tone(ev.tone)
            if ev.say_delta:
                if not self._said_any:
                    self._said_any = True
                    if self._on_first_say:
                        await self._on_first_say()
                await self.push_frame(LLMTextFrame(ev.say_delta), direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._p.buf and self._on_done:
                await self._on_done(self._p.finalize(), self._p.say_text, self._p.buf)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            self._p.reset()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


KokoroTTS = SidecarTTS  # backwards-compatible name

TONE_INSTRUCT = {
    "neutral": "Speak naturally in a relaxed, conversational way.",
    "warm": "Speak warmly and kindly, like a friendly person who cares.",
    "cheerful": "Speak in a bright, cheerful and upbeat tone with a smile in your voice.",
    "excited": "Speak with genuine excitement and energy.",
    "calm": "Speak calmly and softly, slow and reassuring.",
    "empathetic": "Speak gently and empathetically, with understanding and care.",
    "serious": "Speak in a clear, serious and focused tone.",
    "playful": "Speak in a playful, light-hearted and teasing tone.",
}
_TAG_RE = re.compile(r"\[(laugh|laughs|laughing|chuckle|chuckles|sigh|sighs)\]", re.I)
_TAG_INSTRUCT = {
    "laugh": "Laugh out loud naturally while saying this, a real amused laugh.",
    "chuckle": "Chuckle softly while saying this, amused.",
    "sigh": "Begin with a soft sigh.",
}


def qwen_instructions(tone: str, text: str) -> tuple[str, str]:
    """Qwen3-TTS has no inline tags; fold [laugh]/[chuckle]/[sigh] into the style instruction."""
    extra = []
    for m in _TAG_RE.finditer(text):
        key = m.group(1).lower().rstrip("s").replace("laughing", "laugh").replace("laugh", "laugh")
        key = "laugh" if key.startswith("laugh") else ("chuckle" if key.startswith("chuckle") else "sigh")
        if _TAG_INSTRUCT[key] not in extra:
            extra.append(_TAG_INSTRUCT[key])
    clean = re.sub(r"\s{2,}", " ", _TAG_RE.sub("", text)).strip()
    return " ".join([TONE_INSTRUCT.get(tone, TONE_INSTRUCT["neutral"]), *extra]), clean


class QwenOmniTTS(TTSService):
    """Qwen3-TTS served by vLLM-Omni (OpenAI-style /v1/audio/speech), streamed as PCM16 24 kHz."""

    def __init__(self, *, url: str, voice: str, speed: float = 1.0, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True, sample_rate=24000, **kwargs)
        self._url = url.rstrip("/") + "/v1/audio/speech"
        self._voice = voice
        self._speed = speed
        self.tone = "neutral"
        self._session: aiohttp.ClientSession | None = None

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        instructions, clean = qwen_instructions(self.tone, text)
        if not clean:
            return
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
        payload = {
            "input": clean,
            "voice": self._voice,
            "language": "English",
            "instructions": instructions,
            "stream": True,
            "stream_format": "audio",
            "response_format": "pcm",
        }
        try:
            await self.start_tts_usage_metrics(clean)
            async with self._session.post(self._url, json=payload) as resp:
                if resp.status != 200:
                    yield ErrorFrame(error=f"Qwen3-TTS HTTP {resp.status}: {(await resp.text())[:200]}")
                    return
                leftover = b""
                async for chunk in resp.content.iter_any():
                    await self.stop_ttfb_metrics()
                    chunk = leftover + chunk
                    cut = len(chunk) - (len(chunk) % 2)
                    leftover = chunk[cut:]
                    if cut:
                        yield TTSAudioRawFrame(audio=chunk[:cut], sample_rate=24000, num_channels=1, context_id=context_id)
            # same short pause between sentences as Kokoro, so pacing feels even
            yield TTSAudioRawFrame(audio=b"\x00\x00" * int(24000 * 0.18), sample_rate=24000, num_channels=1,
                                   context_id=context_id)
        except Exception as e:  # noqa: BLE001
            yield ErrorFrame(error=f"Qwen3-TTS failed: {e}")
        finally:
            await self.stop_ttfb_metrics()

    async def cleanup(self):
        await super().cleanup()
        if self._session:
            await self._session.close()


class SoftInterruptOutput(FrameProcessor):
    """Fade the bot out instead of cutting it off when the user barges in.

    Placed right before transport.output(). It releases the bot's audio in real
    time, keeping only ~`lead_ms` queued in the transport (TTS produces audio much
    faster than real time, so normally the whole sentence would already sit in
    the transport's buffer where we can't touch it). On an interruption it takes
    the next `fade_ms` of not-yet-played speech, applies a smooth fade-out, plays
    that, and drops the rest, the way a person trails off when someone cuts in.
    """

    def __init__(self, *, fade_ms: int = 300, lead_ms: int = 40, **kwargs):
        super().__init__(**kwargs)
        self._fade_s = fade_ms / 1000
        self._lead_s = lead_ms / 1000
        self._q: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._play_until = 0.0  # monotonic time when audio already released ends

    async def _release_loop(self):
        while True:
            frame, direction = await self._q.get()
            if isinstance(frame, OutputAudioRawFrame):
                now = time.monotonic()
                wait = (self._play_until - now) - self._lead_s
                if wait > 0:
                    await asyncio.sleep(wait)
                dur = len(frame.audio) / 2 / frame.sample_rate / max(frame.num_channels, 1)
                self._play_until = max(self._play_until, time.monotonic()) + dur
            await self.push_frame(frame, direction)

    def _ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._release_loop())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self._interrupt(frame, direction)
        elif isinstance(frame, SystemFrame) or direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        elif isinstance(frame, OutputAudioRawFrame):
            # TTS often delivers a whole sentence as ONE frame (Kokoro: 2-4 s). Slice it into
            # 20 ms pieces so the unplayed remainder stays here (fadeable) instead of being
            # handed to the transport's 1 s buffer in one go, where an interruption is a hard cut.
            self._ensure_task()
            step = max(2, int(frame.sample_rate * 0.02) * 2 * max(frame.num_channels, 1))
            audio = frame.audio
            for i in range(0, len(audio), step):
                piece = audio[i : i + step]
                if isinstance(frame, TTSAudioRawFrame):
                    f = TTSAudioRawFrame(audio=piece, sample_rate=frame.sample_rate,
                                         num_channels=frame.num_channels, context_id=frame.context_id)
                else:
                    f = OutputAudioRawFrame(audio=piece, sample_rate=frame.sample_rate,
                                            num_channels=frame.num_channels)
                await self._q.put((f, direction))
        else:
            self._ensure_task()
            await self._q.put((frame, direction))

    async def _interrupt(self, frame: Frame, direction: FrameDirection):
        # stop releasing, grab the next fade_ms of queued (unplayed) speech
        if self._task is not None:
            self._task.cancel()
            self._task = None
        chunks, need, sr = [], None, 24000
        while not self._q.empty():
            f, _ = self._q.get_nowait()
            if isinstance(f, OutputAudioRawFrame) and (need is None or need > 0):
                sr = f.sample_rate
                if need is None:
                    need = int(self._fade_s * sr) * 2
                chunks.append(f.audio[: need - (need % 2)])
                need -= len(chunks[-1])
        self._play_until = 0.0
        await self.push_frame(frame, direction)  # transport clears its small buffer
        if chunks:
            a = np.frombuffer(b"".join(chunks), dtype=np.int16).astype(np.float32)
            ramp = np.linspace(1.0, 0.0, a.size, dtype=np.float32) ** 1.5
            faded = (a * ramp).astype(np.int16).tobytes()
            await asyncio.sleep(0.02)  # let the transport finish handling the interruption
            await self.push_frame(OutputAudioRawFrame(audio=faded, sample_rate=sr, num_channels=1))

    async def cleanup(self):
        await super().cleanup()
        if self._task is not None:
            self._task.cancel()


__all__ = ["ParakeetSTT", "SidecarTTS", "KokoroTTS", "QwenOmniTTS", "qwen_instructions", "TalkerLLM", "SayExtractor",
           "SoftInterruptOutput", "logger"]
