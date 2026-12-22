# Talker Voice Lab

A voice assistant that keeps talking with you while it looks things up. Ask it something, and a
**talker** (Gemma 4) answers at once while a **thinker** searches Wikipedia in the background.
Change your mind, add to the question, ask something unrelated, or tell it to stop, all mid-search.
Everything runs in one GPU container on Modal, with small open models only.

```
browser mic ─WebRTC─► Silero VAD + Smart Turn v3 ─► Parakeet TDT 0.6B v3 (speech to text)
                                                          │
speaker ◄─WebRTC─ Kokoro 82M (voice) ◄─ sentence by sentence ◄─ TALKER: Gemma 4, forced JSON
                                                          │         ▲
                                     start / change / stop│         │ answer, once nobody is talking
                                                          ▼         │
                                        THINKER: plan ► search ► read ► check, in background tasks
                                                          │
                                        LanceDB: 64k passages from 4,102 Wikipedia articles
```

### What happens when you speak during a search

| You say | The talker picks | What the code does |
|---|---|---|
| "Take your time." | `CHAT` | The search carries on untouched. |
| "Actually, I meant Jaws." / "And what year was it?" | `CHANGE` | Cancels the search and starts one new, combined question. |
| "By the way, when was Little Richard born?" | `SEARCH` | Runs it beside the first one, never mixed. Up to three at once. |
| "Never mind." | `STOP` | Cancels it. |

### Design choices

* **Interrupting the voice never cancels a search.** Cutting the bot off and cancelling its work are two
  different things. Only `CHANGE` and `STOP` touch a search.
* **The model decides, plain code acts.** The reply format is rebuilt for every turn: `CHANGE` and `STOP`
  cannot even be written unless a search is running.
* **A cancelled search cannot answer late.** Each search has a number and its own task. Cancelling ends the task.
* **The first line is the talker's own** ("Let me check who directed that"), and it is told never to guess the
  answer. A fixed "Still searching." is used only after seven quiet seconds, twice at most.
* **Answers wait for a gap.** A finished search is told once neither of you is talking.
* **The voice goes first.** Both roles share one vLLM server. Talker requests have priority over searches.
* **The thinker does not run itself.** Code drives the steps, and checks that every answer really appears in the
  passages. It is an async port of the best pipeline from [omnaiduu/RAG](https://github.com/omnaiduu/RAG).
* **Speech starts early.** `say` is streamed to the voice while it is being written, and the search query is
  written after it, so the query adds no waiting.

### Results so far

Does Gemma 4 E4B make the right call? (Google's 4-bit version, run on a CPU with llama.cpp, temperature 0)

| Test set | Fully right |
|---|---|
| 28 held-out cases, never used to adjust the prompt | 28 |
| 59 cases, some of them used to adjust the prompt | 57 |

"Fully right" means the right action, the right search when two were running, and a query with the right names in it.
These are small, hand-written sets of typed text, so they say nothing about misheard speech.

* Known miss: to "Sorry, not directed, produced." the talker said it would look it up, but started no search.
* Known gap: it sometimes answers a simple follow-up from its own memory instead of searching.
* The thinker's own accuracy was measured in the RAG project: 73% on 347 locked questions, 86% on direct ones.
* **Not measured yet:** this version on a GPU, so real answer times and a real spoken call are still to do.
## Connection: LiveKit Cloud (default)

Direct peer-to-peer WebRTC to a Modal container is blocked on many networks, so the default is
LiveKit Cloud (free Build plan: 5,000 participant-minutes/month, hard cap, no card). On **Start talking**
the server creates a fresh room, the bot joins it from the GPU container, and the page joins with
`livekit-client`. Create the credentials once in the Modal dashboard → **Secrets** → Custom, named
**`livekit`**:

```
LIVEKIT_URL=wss://<your-project>.livekit.cloud
LIVEKIT_API_KEY=API...
LIVEKIT_API_SECRET=...
```

(cloud.livekit.io → your project → Settings → Keys.) "Direct peer-to-peer" is still in the dropdown.

## Deploy (from your laptop, ~2 commands)

```bash
pip install modal
modal setup

git clone https://github.com/omnaiduu/Voice.git && cd Voice
modal deploy modal_app.py
```

Open the printed URL (`https://<workspace>--talker-voice-web.modal.run`).

* **First deploy:** the image build takes ~10–20 min (vLLM + NeMo + Kokoro). Later deploys reuse it.
* **First page load / cold start:** the page shows each part loading (speech, voice, search, Gemma). The first time
  downloads weights into a Modal Volume (a few minutes); after that a cold start is ~2–4 min (vLLM loading +
  CUDA graphs). When everything is green, press **Start talking**.
* Switch **Talker model** in the dropdown to compare E2B vs E4B (both are loaded, switching is instant).

## Cost (one user)

| Setting | GPU | ~Cost while the container is up |
|---|---|---|
| default (`ap-south`, both talkers) | L40S 48 GB | ≈ $3.5–4 / hour (L40S $1.95/h + CPU/RAM, × 1.75 for pinning to Mumbai) |
| `VOICE_REGION=ap` (anywhere in Asia-Pacific) | L40S | ≈ $2.5 / hour (× 1.15), maybe +30–60 ms network |
| `TALKERS=gemma-4-e4b-4bit VOICE_GPU=L4` | L4 24 GB | ≈ $1.6 / hour in Mumbai |

* It **scales to zero**: the page pings the server while open; 5 min after your last call the page stops pinging
  and the GPU shuts down 5 min later. Closing the tab = shuts down after ~5 min. Cost when idle: $0.
* Modal's free Starter plan includes $30/month.
* Stop it immediately any time: `modal app stop talker-voice`.

Deploy-time knobs (set on your machine before `modal deploy`):

```bash
VOICE_REGION=ap-south          # or "ap", "ap-south,ap", ...
VOICE_GPU=L40S,A100-80GB       # first available wins; both talkers need 48 GB+
TALKERS=gemma-4-e2b,gemma-4-e4b   # the biggest one is also the thinker (or set THINKER in the container)
HF_TOKEN=hf_...                # only if Hugging Face asks for auth
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8"   # optional extra vLLM flags (set as a Modal env if needed)
```

## Test the decisions, or type instead of talking

```bash
# 59 cases, plus 28 that were never used to adjust the prompt
python eval/turn_eval.py https://<workspace>--talker-voice-web.modal.run --talker gemma-4-e4b
python eval/turn_eval.py https://<workspace>--talker-voice-web.modal.run --cases turn_cases_heldout.jsonl

# the real talker, thinker and search without audio, against any OpenAI-compatible server
python eval/text_chat.py --llm http://127.0.0.1:8202/v1 --model google/gemma-4-E4B-it --search http://127.0.0.1:8104
```

## Reading the latency chips

Each bot reply shows times measured from **the moment your voice stopped**:

* `turn end +X` – when VAD + Smart Turn decided you were done (biggest knob for "snappiness")
* `LLM 1st tok` – talker time-to-first-token
* `say starts +X` – first spoken character decoded from the JSON
* `TTS audio +X` – first Kokoro audio for sentence one
* **`first word`** – first audio sent to you (add ~50–150 ms network + browser playback)

Wiring-only overhead measured without models (fake STT/LLM/TTS, `tests/e2e_fake_models.py`) is ~0.4 s;
real models add their compute on top.

## Troubleshooting

* **"WebRTC connection failed"**: your network blocks direct UDP. Try another network/hotspot; if needed we add a
  TURN server (e.g. Cloudflare Calls TURN or Twilio) to `ICE_SERVERS` in `talker_voice/server.py` and the page.
* **A model shows `crashed` / `timeout`**: `modal app logs talker-voice` shows the vLLM / NeMo / Kokoro output.
  Out-of-memory on start → lower `E2B_GPU_GIB` / `E4B_GPU_GIB` in `talker_voice/config.py` or use `A100-80GB`.
* **No GPU in ap-south for a long time**: deploy with `VOICE_REGION=ap-south,ap`.
* **Security**: the URL is public (anyone with it can use your GPU). Stop the app when you're done testing.

## Layout

```
modal_app.py                 Modal image (separate venvs) + the single GPU web function
talker_voice/bot.py          the Pipecat pipeline for one call
talker_voice/talker.py       what the talker sees each turn, and what its decision does
talker_voice/structured.py   talker prompt, reply format, streaming JSON parser
talker_voice/jobs.py         background searches: start, change, stop, hand over answers
talker_voice/thinker.py      the search procedure: plan, search, read, check
talker_voice/floor.py        when the bot may start talking by itself
talker_voice/services.py     Parakeet, Kokoro and talker services, soft interruption fade
talker_voice/server.py       web page, call setup, starts all the model servers
talker_voice/sidecars/       Parakeet, Kokoro and Wikipedia search servers
eval/                        decision test sets, typed version of the bot
tests/                       unit tests + a whole call with fake models
```

Local checks (no GPU):

```bash
pip install 'pipecat-ai[webrtc,silero,local-smart-turn,openai,livekit]==1.16.0' aiohttp 'fastapi[standard]' pytest
python -m pytest tests
PYTHONPATH=. python tests/e2e_fake_models.py one_short_sentence.wav   # a whole call over real WebRTC, needs ffmpeg
```
