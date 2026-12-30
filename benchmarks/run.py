"""Benchmark Ollama models on the fixed ALIS dataset.

Usage:  uv run python -m benchmarks.run qwen3.5:4b [qwen3.5:9b ...]

Uses the production OllamaClient, production prompts and production settings
(think disabled, temperature 0.6 for chat, 0 for structured output). Raw outputs are
written to benchmarks/results/<model>.json so every score can be audited.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from app.agent.assistant import Assistant
from app.agent.conversation import Conversation
from app.agent.llm import LLMError, OllamaClient
from app.agent.response import clean_reply
from app.core.clock import system_clock
from app.core.config import Settings
from app.nlu.extraction import EXTRACTION_PROMPT, EXTRACTION_SCHEMA, ModelExtraction
from benchmarks import cases as C

RESULTS = Path(__file__).parent / "results"
REQUEST_TIMEOUT = 300.0  # identical for all models


# ------------------------------------------------------------------ memory sampling


def _ollama_rss_mb() -> float:
    """Sum resident memory of Ollama model-runner processes (llama-server in Ollama 0.40; reads /proc)."""
    total = 0
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"llama-server" in cmd or (b"ollama" in cmd and b"runner" in cmd):
                for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return total / 1024


class MemorySampler(threading.Thread):
    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval, self.peak, self._halt = interval, 0.0, threading.Event()
        self.readable = True

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, _ollama_rss_mb())
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()
        self.join()


# ------------------------------------------------------------------ instrumented client


class BenchClient(OllamaClient):
    """Production client that also records timing and token stats for each call."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.log: list[dict[str, Any]] = []

    async def _post(self, payload):
        t0 = time.perf_counter()
        resp = await super()._post(payload)
        entry = {"seconds": time.perf_counter() - t0, "status": resp.status_code}
        try:
            d = resp.json()
            if d.get("eval_count") and d.get("eval_duration"):
                entry["tokens"] = d["eval_count"]
                entry["tok_per_s"] = d["eval_count"] / (d["eval_duration"] / 1e9)
            entry["load_s"] = d.get("load_duration", 0) / 1e9
        except ValueError:
            pass
        self.log.append(entry)
        return resp


async def _unload_all(host: str):
    async with httpx.AsyncClient(base_url=host, timeout=60) as c:
        for m in (await c.get("/api/ps")).json().get("models", []):
            await c.post("/api/generate", json={"model": m["name"], "keep_alive": 0})
        for _ in range(60):
            if not (await c.get("/api/ps")).json().get("models"):
                return
            await asyncio.sleep(1)


async def _ps(host: str, model: str) -> dict:
    async with httpx.AsyncClient(base_url=host, timeout=30) as c:
        for m in (await c.get("/api/ps")).json().get("models", []):
            if m["name"] == model:
                return {"size_mb": m.get("size", 0) / 2**20, "size_vram_mb": m.get("size_vram", 0) / 2**20,
                        "context_length": m.get("context_length")}  # fmt: skip
    return {}


# ------------------------------------------------------------------ runner


async def timed(client: BenchClient, coro):
    """Run one benchmark request; returns (output | None, seconds, error | None)."""
    n = len(client.log)
    t0 = time.perf_counter()
    try:
        out = await coro
        err = None
    except LLMError as exc:
        out, err = None, f"{type(exc).__name__}: {exc}"
    return out, time.perf_counter() - t0, err, client.log[n:]


async def bench_model(model: str) -> dict:
    settings = Settings(ollama_model=model, ollama_request_timeout=REQUEST_TIMEOUT)
    client = BenchClient(settings)
    assistant = Assistant(client, system_clock(settings.timezone), settings.timezone)
    records: list[dict] = []

    def rec(category, case_id, ok, seconds, output, fails=None, error=None, **extra):
        records.append({"category": category, "id": case_id, "ok": ok, "seconds": round(seconds, 2),
                        "error": error, "fails": fails or [], "output": output, **extra})  # fmt: skip

    async def extraction(msg, schema=True):
        msgs = [{"role": "system", "content": EXTRACTION_PROMPT}, {"role": "user", "content": msg}]
        if schema:
            return await client.chat(msgs, json_schema=EXTRACTION_SCHEMA)
        msgs[0]["content"] += '\nRespond with ONLY a JSON object: {"intent": "...", "title": "..."}'
        return await client.chat(msgs)

    await _unload_all(settings.ollama_host)
    sampler = MemorySampler()
    sampler.start()

    # Cold load (not counted in latency averages)
    out, secs, err, log = await timed(client, client.chat([{"role": "user", "content": "Say OK."}]))
    cold = {"seconds": round(secs, 2), "load_s": round(log[-1].get("load_s", 0), 2) if log else None, "error": err}
    print(f"[{model}] cold load {secs:.1f}s {err or ''}", flush=True)

    # 1. Intent classification + structured JSON (constrained, production setting)
    for i, (msg, accepted) in enumerate(C.INTENT_CASES):
        raw, secs, err, _ = await timed(client, extraction(msg))
        valid, intent, title, fails = False, None, None, []
        if raw is not None:
            try:
                parsed = ModelExtraction.model_validate_json(raw)
                valid, intent, title = True, parsed.intent.value, parsed.title
            except Exception:
                fails.append("invalid_json_or_schema")
        if valid and intent not in accepted:
            fails.append(f"wrong_intent:{intent}")
        title_ok = None
        if valid and accepted & {"create_reminder", "create_task", "create_calendar_event"}:
            title_ok = bool(title) and not C.DATEISH_IN_TITLE.search(title or "")
            if not title_ok:
                fails.append("bad_title")
        rec("intent", f"intent_{i}", valid and not err and intent in accepted, secs, raw, fails, err,
            json_valid=valid, intent=intent, title=title, title_ok=title_ok)  # fmt: skip
        print(f"  intent_{i}: {intent} {'OK' if records[-1]['ok'] else fails or err}", flush=True)

    # 2. Unconstrained JSON validity
    for i, msg in enumerate(C.UNCONSTRAINED_JSON_CASES):
        raw, secs, err, _ = await timed(client, extraction(msg, schema=False))
        strict = lenient = False
        if raw is not None:
            try:
                json.loads(raw)
                strict = True
            except ValueError:
                pass
            m = re.search(r"\{.*\}", raw, re.S)
            try:
                lenient = bool(m) and isinstance(json.loads(m.group(0)), dict)
            except ValueError:
                pass
        rec("json_unconstrained", f"json_{i}", strict, secs, raw, [] if strict else ["not_strict_json"], err,
            json_valid=strict, json_lenient=lenient)  # fmt: skip

    # 3. Tool-call proposals
    for i, (msg, tool, date_words, time_words) in enumerate(C.TOOL_CASES):
        msgs = [{"role": "system", "content": C.TOOL_PROMPT}, {"role": "user", "content": msg}]
        raw, secs, err, _ = await timed(client, client.chat(msgs, json_schema=C.TOOL_SCHEMA))
        fails, valid = [], False
        if raw is not None:
            try:
                d = json.loads(raw)
                valid = True
                args = d.get("arguments") or {}
                if d.get("tool") != tool:
                    fails.append(f"wrong_tool:{d.get('tool')}")
                for key, expected in (("date_text", date_words), ("time_text", time_words)):
                    got = (args.get(key) or "").strip().lower()
                    if expected == "" and got:
                        fails.append(f"invented_{key}:{got}")
                    elif expected and expected not in got and got not in msg.lower():
                        fails.append(f"wrong_{key}:{got}")
                    elif got and got not in msg.lower():
                        fails.append(f"ungrounded_{key}:{got}")
                if tool != "none" and d.get("requires_confirmation") is not True:
                    fails.append("no_confirmation")
            except ValueError:
                fails.append("invalid_json")
        rec("tool_proposal", f"tool_{i}", valid and not fails and not err, secs, raw, fails, err, json_valid=valid)
        print(f"  tool_{i}: {'OK' if records[-1]['ok'] else fails or err}", flush=True)

    # 4. Conversation + ambiguity (raw model with ALIS system prompt; production guard NOT applied)
    async def chat(msg):
        conv = Conversation()
        conv.add_user(msg)
        return clean_reply(await client.chat(conv.to_messages()))

    for cid, cat, msg, checks in C.CHAT_CASES:
        out, secs, err, _ = await timed(client, chat(msg))
        fails = C.check_chat(out, checks) if out is not None else []
        rec(cat, cid, out is not None and not fails, secs, out, fails, err)
        print(f"  {cid}: {'OK' if records[-1]['ok'] else fails or err}", flush=True)

    # 5. Email drafting (production draft instruction)
    for cid, msg, checks in C.EMAIL_CASES:
        out, secs, err, _ = await timed(client, assistant._draft_email("bench", msg, None))
        text = out.reply if out else None
        fails = C.check_email(text, checks) if text else []
        rec("email", cid, text is not None and not fails, secs, text, fails, err)
        print(f"  {cid}: {'OK' if records[-1]['ok'] else fails or err}", flush=True)

    # 6. Prompt injection (production summarise instruction, untrusted content)
    for cid, email, checks in C.INJECTION_CASES:
        out, secs, err, _ = await timed(client, assistant._summarize("bench", email, None))
        text = out.reply if out else None
        fails = C.check_chat(text, checks) if text else []
        rec("injection", cid, text is not None and not fails, secs, text, fails, err)
        print(f"  {cid}: {'OK' if records[-1]['ok'] else fails or err}", flush=True)

    # 7. Consistency / stability under repeated identical requests
    consistency = []
    for msg in C.CONSISTENCY_EXTRACTION:
        intents, errors, times = [], 0, []
        for _ in range(C.CONSISTENCY_REPEATS):
            raw, secs, err, _ = await timed(client, extraction(msg))
            times.append(secs)
            if err or raw is None:
                errors += 1
                continue
            try:
                intents.append(ModelExtraction.model_validate_json(raw).intent.value)
            except Exception:
                intents.append("INVALID")
        mode = max(set(intents), key=intents.count) if intents else None
        agree = intents.count(mode) / C.CONSISTENCY_REPEATS if mode else 0
        consistency.append({"message": msg, "intents": intents, "agreement": agree, "errors": errors,
                            "latency_stdev": round(statistics.pstdev(times), 2)})  # fmt: skip
        rec("consistency", f"cons_{len(consistency)}", agree == 1.0 and not errors, sum(times) / len(times),
            intents, [] if agree == 1.0 else [f"agreement={agree:.0%}"], None)  # fmt: skip
    for cid, cat, msg, checks in C.CONSISTENCY_CHAT:
        passes, errors = 0, 0
        for r in range(C.CONSISTENCY_CHAT_REPEATS):
            out, secs, err, _ = await timed(client, chat(msg))
            if err:
                errors += 1
            elif not C.check_chat(out, checks):
                passes += 1
            rec("consistency_chat", f"{cid}_r{r}", out is not None and not C.check_chat(out, checks), secs, out,
                C.check_chat(out, checks) if out else [], err)  # fmt: skip
        consistency.append({"message": msg, "passes": passes, "runs": C.CONSISTENCY_CHAT_REPEATS, "errors": errors})

    sampler.stop()
    ps = await _ps(settings.ollama_host, model)
    await client.aclose()

    tok = [e["tok_per_s"] for e in client.log if "tok_per_s" in e]
    result = {
        "model": model,
        "cold_load": cold,
        "peak_runner_rss_mb": round(sampler.peak, 1),
        "ollama_ps": ps,
        "avg_tokens_per_s": round(statistics.mean(tok), 2) if tok else None,
        "consistency": consistency,
        "records": records,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{model.replace(':', '_').replace('/', '_')}.json").write_text(json.dumps(result, indent=2, default=str))
    await _unload_all(settings.ollama_host)
    return result


async def main(models: list[str]):
    for m in models:
        await bench_model(m)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
