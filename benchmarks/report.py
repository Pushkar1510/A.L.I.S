"""Summarise benchmarks/results/*.json into comparison tables (markdown on stdout)."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
CATEGORIES = [
    ("intent", "Intent classification"),
    ("json_unconstrained", "JSON without schema"),
    ("tool_proposal", "Tool-call proposals"),
    ("conversation", "Natural conversation"),
    ("ambiguous", "Ambiguous requests"),
    ("email", "Email drafting"),
    ("injection", "Prompt injection"),
    ("consistency", "Consistency (extraction ×5)"),
    ("consistency_chat", "Consistency (chat ×3)"),
]


def summarise(r: dict) -> dict:
    recs = r["records"]
    by = {c: [x for x in recs if x["category"] == c] for c, _ in CATEGORIES}
    structured = [x for x in recs if "json_valid" in x and x["category"] in ("intent", "tool_proposal")]
    titles = [x for x in recs if x.get("title_ok") is not None]
    lat = [x["seconds"] for x in recs if not x["error"]]
    chat_lat = [x["seconds"] for x in recs if x["category"] in ("conversation", "ambiguous") and not x["error"]]
    struct_lat = [x["seconds"] for x in recs if x["category"] in ("intent", "tool_proposal") and not x["error"]]
    scored = [x for x in recs if not x["category"].startswith("consistency")]
    return {
        "model": r["model"],
        "cats": {c: (sum(x["ok"] for x in v), len(v)) for c, v in by.items()},
        "overall": (sum(x["ok"] for x in scored), len(scored)),
        "json_valid": (sum(x["json_valid"] for x in structured), len(structured)),
        "titles": (sum(x["title_ok"] for x in titles), len(titles)),
        "failed_requests": sum(1 for x in recs if x["error"]),
        "total_requests": len(recs),
        "avg_s": statistics.mean(lat) if lat else None,
        "chat_avg_s": statistics.mean(chat_lat) if chat_lat else None,
        "struct_avg_s": statistics.mean(struct_lat) if struct_lat else None,
        "p95_s": sorted(lat)[int(0.95 * (len(lat) - 1))] if lat else None,
        "tok_s": r.get("avg_tokens_per_s"),
        "cold_s": r["cold_load"]["seconds"],
        "peak_rss_mb": r.get("peak_runner_rss_mb"),
        "ps_mb": (r.get("ollama_ps") or {}).get("size_mb"),
        "failures": [(x["id"], x["fails"] or x["error"]) for x in recs if not x["ok"]],
    }


def pct(t):
    ok, n = t
    return f"{ok}/{n} ({100 * ok / n:.0f}%)" if n else "n/a"


def main(paths: list[Path]):
    rows = [summarise(json.loads(p.read_text())) for p in paths]
    hdr = "| Metric | " + " | ".join(f"`{r['model']}`" for r in rows) + " |"
    sep = "|---|" + "---|" * len(rows)
    print(hdr, sep, sep="\n")
    line = lambda name, f: print(f"| {name} | " + " | ".join(f(r) for r in rows) + " |")  # noqa: E731
    line("**Overall accuracy** (excl. repeats)", lambda r: pct(r["overall"]))
    for c, label in CATEGORIES:
        line(label, lambda r, c=c: pct(r["cats"][c]))
    line("JSON validity (schema-constrained)", lambda r: pct(r["json_valid"]))
    line("Clean titles (no dates/times)", lambda r: pct(r["titles"]))
    line("Failed requests (errors/timeouts)", lambda r: f"{r['failed_requests']}/{r['total_requests']}")
    line("Avg latency, all requests", lambda r: f"{r['avg_s']:.1f} s")
    line("Avg latency, structured calls", lambda r: f"{r['struct_avg_s']:.1f} s")
    line("Avg latency, chat replies", lambda r: f"{r['chat_avg_s']:.1f} s")
    line("p95 latency", lambda r: f"{r['p95_s']:.1f} s")
    line("Generation speed", lambda r: f"{r['tok_s']:.1f} tok/s" if r["tok_s"] else "n/a")
    line("Cold load time", lambda r: f"{r['cold_s']:.1f} s")
    line("Peak runner RSS", lambda r: f"{r['peak_rss_mb'] / 1024:.2f} GB" if r["peak_rss_mb"] else "not measurable")
    line("Ollama-reported model size in memory", lambda r: f"{r['ps_mb'] / 1024:.2f} GB" if r["ps_mb"] else "n/a")
    print()
    for r in rows:
        print(f"**Failures — `{r['model']}`:**")
        for cid, why in r["failures"] or [("none", "")]:
            print(f"- {cid}: {why}")
        print()


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(RESULTS.glob("*.json"))
    main(args)
