"""Type to the bot instead of speaking: the real talker, thinker and search, without audio.

    python eval/text_chat.py --llm http://127.0.0.1:8202/v1 --model google/gemma-4-E4B-it --search http://127.0.0.1:8104

Same rules as a call: finished searches are told to you by themselves, and you can change, add to or
stop a search while it runs. With --script, lines come from a file; "@wait" waits for all running
searches to finish and be told, "@3" waits three seconds, and "@step" waits for the next search step, if one is running.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent.parent))
from talker_voice.jobs import SearchJobs  # noqa: E402
from talker_voice.talker import Talker  # noqa: E402
from talker_voice.thinker import ModelClient, SearchClient, Thinker  # noqa: E402

NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--search", required=True)
    ap.add_argument("--script")
    args = ap.parse_args()
    t0 = time.monotonic()
    stepped = asyncio.Event()

    def show(who: str, text: str):
        print(f"[{time.monotonic() - t0:6.1f}s] {who:8} {text}", flush=True)

    def on_event(e: dict):
        stepped.set()
        if e["type"] == "search_step":
            show(f"  #{e['id']}", f"step {e['n']}/{e['of']}: {e['lookup']}" + (f" -> {e['found']}" if "found" in e else ""))
        else:
            extra = f" -> {e['answer']} (found: {e['found']}, {e['source']}, {e['seconds']} s)" if "answer" in e else ""
            show(f"  #{e['id']}", f"{e['status'].upper()}: {e['question']}{extra}")

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as http:
        thinker = Thinker(ModelClient(http, args.llm, args.model, NO_THINKING), SearchClient(http, args.search))
        jobs = SearchJobs(thinker.solve, on_event)
        talker = Talker(jobs)
        history: list[dict] = []
        turn = asyncio.Lock()

        async def reply():
            talker.add_results(history)
            messages, fmt = talker.request(history)
            body = {"model": args.model, "messages": messages, "response_format": fmt, "temperature": 0.0,
                    "max_tokens": 300, **NO_THINKING}
            async with http.post(args.llm.rstrip("/") + "/chat/completions", json=body) as r:
                out = json.loads((await r.json())["choices"][0]["message"]["content"])
            show("BOT", f"({out['action']}) {out['say']}")
            history.append({"role": "assistant", "content": out["say"]})
            talker.heard()
            talker.act(out)

        async def announce():
            while True:
                await asyncio.sleep(0.2)
                if talker.has_news and not turn.locked():
                    async with turn:
                        if talker.has_news:
                            await reply()

        announcing = asyncio.create_task(announce())
        lines = iter(Path(args.script).read_text().splitlines()) if args.script else None
        while True:
            line = next(lines, None) if lines else await asyncio.to_thread(lambda: sys.stdin.readline() or None)
            if line is None:
                break
            line = line.strip()
            if line == "@wait":
                while jobs.running or talker.has_news or turn.locked():
                    await asyncio.sleep(0.1)
            elif line == "@step":
                stepped.clear()
                while jobs.running and not stepped.is_set():
                    await asyncio.sleep(0.05)
            elif line.startswith("@"):
                await asyncio.sleep(float(line[1:]))
            elif line:
                async with turn:
                    show("YOU", line)
                    history.append({"role": "user", "content": line})
                    await reply()
        announcing.cancel()
        jobs.stop_all()


asyncio.run(main())
