"""Does the talker make the right call? Chat on, start a search, change it, or stop it.

Runs every line of turn_cases.jsonl with the same prompt, notes and forced JSON format as the voice
bot, at temperature 0, against any OpenAI-compatible server or the deployed app:

    python eval/turn_eval.py http://127.0.0.1:8202/v1 google/gemma-4-E4B-it
    python eval/turn_eval.py https://<workspace>--talker-voice-web.modal.run --talker gemma-4-e2b

A case is right when the action is right, the right search was picked (if two were running), and the
query mentions what it must ("a|b" means either word) and nothing from an unrelated search.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent.parent))
from talker_voice.jobs import Search  # noqa: E402
from talker_voice.talker import build_request  # noqa: E402


def problems(case: dict, reply: dict) -> list[str]:
    if reply.get("action") != case["expect"]:
        return [f"{reply.get('action')} instead of {case['expect']}"]
    out = []
    if case.get("search") and reply.get("search") != case["search"]:
        out.append(f"picked search {reply.get('search')} instead of {case['search']}")
    query = (reply.get("query") or "").lower()
    out += [f"query lacks '{w}'" for w in case.get("query_has", []) if not any(x in query for x in w.split("|"))]
    out += [f"query mentions '{w}'" for w in case.get("query_lacks", []) if w in query]
    return out


async def run_case(session, args, case: dict) -> tuple[dict, float]:
    turns = [*case.get("history", []), case["user"]]
    history = [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)]
    t0 = time.perf_counter()
    if args.model is None:  # a deployed app: it builds the same request itself
        async with session.post(args.url.rstrip("/") + "/api/chat",
                                json={"talker": args.talker, "history": history, "running": case.get("running", [])}) as r:
            if r.status != 200:
                sys.exit(f"HTTP {r.status}: {(await r.text())[:300]}")
            d = await r.json()
            return d["parsed"] or {"raw": d["raw"]}, time.perf_counter() - t0
    messages, fmt = build_request(history, [Search(i, q) for i, q in enumerate(case.get("running", []), 1)])
    body = {"model": args.model, "messages": messages, "response_format": fmt, "temperature": 0.0, "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False}}
    async with session.post(args.url.rstrip("/") + "/chat/completions", json=body) as r:
        if r.status != 200:
            sys.exit(f"HTTP {r.status}: {(await r.text())[:300]}")
        text = (await r.json())["choices"][0]["message"]["content"]
    try:
        return json.loads(text), time.perf_counter() - t0
    except json.JSONDecodeError:
        return {"raw": text}, time.perf_counter() - t0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="an OpenAI-compatible /v1 address, or the deployed app's address")
    ap.add_argument("model", nargs="?", help="model name; leave out for the deployed app")
    ap.add_argument("--talker", default="gemma-4-e4b", help="which talker to test on the deployed app")
    ap.add_argument("--only", help="run only cases expecting this action")
    ap.add_argument("--cases", default="turn_cases.jsonl", help="turn_cases_heldout.jsonl was never used to adjust the prompt")
    ap.add_argument("--every", type=int, default=1, help="run every Nth case, for a quick look")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--out", help="write every reply to this file")
    args = ap.parse_args()
    cases = [json.loads(x) for x in (Path(__file__).parent / args.cases).read_text().splitlines()]
    cases = [c for c in cases if args.only in (None, c["expect"])][:: args.every]

    gate = asyncio.Semaphore(args.parallel)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:

        async def one(c):
            async with gate:
                return await run_case(session, args, c)

        results = await asyncio.gather(*(one(c) for c in cases))

    right, total, action_right, log = Counter(), Counter(), 0, []
    for c, (reply, secs) in zip(cases, results):
        bad = problems(c, reply)
        group = f"{c['expect']} ({len(c.get('running', []))} running)"
        total[group] += 1
        right[group] += not bad
        action_right += reply.get("action") == c["expect"]
        log.append({**c, "reply": reply, "problems": bad, "seconds": round(secs, 2)})
        if bad:
            print(f"WRONG  {c['user']!r}\n       {'; '.join(bad)}\n       {json.dumps(reply, ensure_ascii=False)}")
    n = len(cases)
    print(f"\n{args.model or args.talker}: fully right {sum(right.values())}/{n}, right action {action_right}/{n}, "
          f"median {statistics.median(s for _, s in results):.1f} s per reply")
    for g in sorted(total):
        print(f"  {g:22} {right[g]}/{total[g]}")
    if args.out:
        Path(args.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log))


asyncio.run(main())
