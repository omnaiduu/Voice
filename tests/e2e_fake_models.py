"""End-to-end test of a whole call WITHOUT a GPU.

Runs the real FastAPI server, the real Pipecat pipeline and a real WebRTC client (aiortc) that
speaks a WAV file whenever the script tells it to. Speech recognition, Gemma, the voice and the
Wikipedia search are tiny fake servers on the usual ports. The call goes:

    1. ask a question                       -> a search starts, the bot says it is checking
    2. change your mind while it searches   -> the first search is cancelled, a combined one starts
    3. chat, and cut the bot off            -> the voice fades out, the search carries on
    4. the search finishes                  -> the bot tells you by itself, once nobody is talking

    PYTHONPATH=. python tests/e2e_fake_models.py path/to/one_short_sentence.wav
"""

import asyncio
import fractions
import json
import math
import struct
import subprocess
import sys
import time

import aiohttp
import numpy as np
import uvicorn
from aiohttp import web
from aiortc import AudioStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame

from talker_voice import server
from talker_voice.config import ASR_PORT, SEARCH_PORT, TALKERS, THINKER, TTS_PORT

RATE = 48000
CLIP = np.frombuffer(
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", sys.argv[1], "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                   capture_output=True, check=True).stdout, dtype=np.int16)
STORY = "Once upon a time there was a shark. " + "It swam and swam around the island. " * 6

# what the fake speech recognition hears, and what the fake talker decides, turn by turn
TURNS = {
    "Who directed Inception?": {"action": "SEARCH", "tone": "calm", "say": "Let me check who directed it.",
                                "query": "Who directed Inception?"},
    "Actually, I meant Jaws.": {"action": "CHANGE", "tone": "calm", "say": "Sure, Jaws instead.",
                                "query": "Who directed Jaws?"},
    "Tell me a story meanwhile.": {"action": "CHAT", "tone": "playful", "say": STORY},
    "Haha, okay, stop there.": {"action": "CHAT", "tone": "playful", "say": "Okay!"},
}
RESULT = {"action": "CHAT", "tone": "cheerful", "say": "Found it. Jaws was directed by Steven Spielberg."}
PASSAGE = {"idx": 0, "id": "c0", "title": "Jaws (film)", "section": "",
           "text": "Jaws is a 1975 film directed by Steven Spielberg."}

heard = iter(TURNS)
spoken: list[tuple[float, str]] = []  # (time, text) of every voice request
talker_calls: list[tuple[float, list, list]] = []  # (time, messages, allowed actions)
errors: list[str] = []


async def fake_asr(req):
    await req.read()
    return web.json_response({"text": next(heard, ""), "ms": 12.0})


async def fake_tts(req):
    data = await req.json()
    spoken.append((time.time(), data["text"]))
    resp = web.StreamResponse()
    await resp.prepare(req)
    pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 24000))) for i in range(36000))
    for i in range(0, len(pcm), 4801):  # an odd size, to test that samples are put back together
        await resp.write(pcm[i : i + 4801])
    return resp


release = asyncio.Event()  # the thinker's last step waits for this


async def fake_vllm(req):
    body = await req.json()
    last = body["messages"][-1]["content"]
    if not body.get("stream"):  # the thinker
        if body["priority"] != 1:
            errors.append("a search does not give way to the voice")
        if "smallest lookup steps" in last:
            out = {"steps": [last.rsplit("QUESTION: ", 1)[1]], "exact_terms": []}
        else:
            await release.wait()
            out = {"quote": PASSAGE["text"], "answer": "Steven Spielberg"}
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": json.dumps(out)}}]})

    shapes = body["response_format"]["json_schema"]["schema"]["anyOf"]
    allowed = [s["properties"]["action"]["enum"][0] for s in shapes]
    talker_calls.append((time.time(), body["messages"], allowed))
    reply = RESULT if "Tell the user now" in last else next((r for t, r in TURNS.items() if last.endswith(t)), None)
    if reply is None or reply["action"] not in allowed:
        errors.append(f"unexpected talker request: {last!r}, allowed {allowed}")
        reply = RESULT
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
    text = json.dumps(reply)
    for i in range(0, len(text), 3):
        chunk = {**base, "choices": [{"index": 0, "delta": {"content": text[i : i + 3]}, "finish_reason": None}]}
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await asyncio.sleep(0.003)
    end = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    await resp.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
    return resp


async def fake_search(req):
    return web.json_response({"passages": [PASSAGE]})


async def start_fakes():
    for port, routes in {
        ASR_PORT: [web.post("/transcribe", fake_asr)],
        TTS_PORT: [web.post("/tts", fake_tts)],
        SEARCH_PORT: [web.post("/search", fake_search), web.post("/around", fake_search)],
        TALKERS[THINKER]["port"]: [web.post("/v1/chat/completions", fake_vllm)],
    }.items():
        a = web.Application()
        a.add_routes(routes)
        r = web.AppRunner(a)
        await r.setup()
        await web.TCPSite(r, "127.0.0.1", port).start()


class Mic(AudioStreamTrack):
    """Silence, until speak() plays the clip."""

    def __init__(self):
        super().__init__()
        self._left, self._n, self._t0 = np.zeros(0, np.int16), 0, None

    def speak(self):
        self._left = CLIP

    async def recv(self):
        n = RATE // 50
        self._t0 = self._t0 or time.time()
        await asyncio.sleep(max(0, self._t0 + self._n / RATE - time.time()))
        piece, self._left = self._left[:n], self._left[n:]
        f = AudioFrame(format="s16", layout="mono", samples=n)
        f.planes[0].update(np.pad(piece, (0, n - len(piece))).tobytes())
        f.pts, f.sample_rate, f.time_base = self._n, RATE, fractions.Fraction(1, RATE)
        self._n += n
        return f


async def main():
    await start_fakes()
    server.ensure_started = lambda: None  # don't boot the real models
    server.STATUS.update({"asr": "ready", "search": "ready", "kokoro": "ready", THINKER: "ready"})
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=8800, log_level="warning"))
    asyncio.create_task(srv.serve())
    await asyncio.sleep(1.5)

    pc, mic = RTCPeerConnection(), Mic()
    pc.addTransceiver(mic, direction="sendrecv")
    pc.addTransceiver("video", direction="recvonly")
    dc = pc.createDataChannel("app")
    events: list[tuple[float, dict]] = []
    levels: list[tuple[float, float]] = []  # (time, loudness) of the bot's audio as received

    @dc.on("message")
    def on_msg(m):
        events.append((time.time(), json.loads(m)))
        print("EVENT", m[:170])

    @dc.on("open")
    def on_open():
        async def ping():
            while dc.readyState == "open":
                dc.send("ping")
                await asyncio.sleep(1)

        asyncio.ensure_future(ping())

    @pc.on("track")
    def on_track(track):
        async def drain():
            while True:
                try:
                    a = (await track.recv()).to_ndarray().astype(np.float32)
                except Exception:  # noqa: BLE001 - the call ended
                    return
                levels.append((time.time(), float(np.sqrt((a**2).mean()))))

        if track.kind == "audio":
            asyncio.ensure_future(drain())

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as s:
        async with s.post("http://127.0.0.1:8800/api/offer", json={
            "sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "talker": THINKER}) as r:
            assert r.status == 200, await r.text()
            ans = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))

    async def until(what: str, test, timeout: float = 15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            hit = next((e for e in events if test(e[1])), None)
            if hit:
                return hit[0]
            await asyncio.sleep(0.05)
        raise AssertionError(f"never happened: {what}")

    def count(**want):
        return sum(all(m.get(k) == v for k, v in want.items()) for _, m in events)

    async def until_quiet():
        while events[-1][1] != {"type": "state", "state": "idle"}:
            await asyncio.sleep(0.05)

    ok = False
    try:
        await until("connected", lambda m: m["type"] == "ready")
        await asyncio.sleep(1)
        mic.speak()
        await until("search 1 starts", lambda m: m["type"] == "search" and m["id"] == 1 and m["status"] == "running")
        await asyncio.wait_for(until_quiet(), 10)

        mic.speak()
        await until("search 1 is cancelled", lambda m: m["type"] == "search" and m["id"] == 1 and m["status"] == "cancelled")
        await until("search 2 replaces it", lambda m: m["type"] == "search" and m["id"] == 2 and m["replaces"] == 1)
        await asyncio.wait_for(until_quiet(), 10)

        mic.speak()
        await until("the story starts", lambda m: m["type"] == "bot" and m["text"] == STORY)
        await asyncio.sleep(1.5)
        mic.speak()
        t_cut = await until("the bot is interrupted", lambda m: m["type"] == "interrupted")
        await until("it answers the interruption", lambda m: m["type"] == "bot" and m["text"] == "Okay!")
        assert count(type="search", id=2, status="cancelled") == 0, "interrupting the voice stopped the search"
        fade = [r for t, r in levels if t_cut - 0.1 < t < t_cut + 0.5 and r > 50]
        assert len(fade) >= 5 and fade[-1] < 0.5 * max(fade), f"no fade-out: {[round(x) for x in fade]}"

        release.set()  # the answer arrives while the bot is still replying
        t_done = await until("search 2 finishes", lambda m: m["type"] == "search" and m["id"] == 2 and m["status"] == "done")
        await until("the bot tells the answer", lambda m: m["type"] == "bot" and m["text"] == RESULT["say"])
        told = [c for c in talker_calls if "Tell the user now" in c[1][-1]["content"]]
        assert len(told) == 1, f"the answer was announced {len(told)} times"
        speaking = [t for t, m in events if m == {"type": "state", "state": "speaking"} and t < told[0][0]][-1]
        idle = [t for t, m in events if m == {"type": "state", "state": "idle"} and t < told[0][0]][-1]
        assert idle > speaking, "the bot announced the answer over its own voice"
        await asyncio.sleep(2)
        assert spoken[-1][1].startswith("Jaws was directed by"), spoken[-1]
        assert count(type="search", id=1, status="done") == 0, "a cancelled search delivered an answer"
        assert not errors, errors
        print(f"\nanswer ready -> told to the user: {told[0][0] - t_done:.1f} s (waited for the bot to finish talking)")
        ok = True
    except (AssertionError, asyncio.TimeoutError) as e:
        print("\nPROBLEM:", e or repr(e), errors)
    print("spoken:", [t for _, t in spoken])
    print("\nRESULT:", "PASS" if ok else "FAIL")
    await pc.close()
    srv.should_exit = True
    await asyncio.sleep(0.5)
    sys.exit(0 if ok else 1)


asyncio.run(main())
