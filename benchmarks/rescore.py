"""Re-score saved raw outputs with the current checks (no model calls).

Writes the corrected verdicts back into each results file, keeping the original
verdict as `ok_original` / `fails_original` so both are auditable.
"""

import json
from pathlib import Path

from benchmarks import cases as C

RESULTS = Path(__file__).parent / "results"
CHECKS = {cid: (cat, chk) for cid, cat, _, chk in C.CHAT_CASES}
EMAIL = {cid: chk for cid, _, chk in C.EMAIL_CASES}
INJ = {cid: chk for cid, _, chk in C.INJECTION_CASES}

def main() -> None:
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text())
        changed = 0
        for r in data["records"]:
            if r["error"] or r["output"] is None:
                continue
            base = r["id"].rsplit("_r", 1)[0] if r["category"] == "consistency_chat" else r["id"]
            if r["category"] in ("conversation", "ambiguous", "consistency_chat"):
                fails = C.check_chat(r["output"], CHECKS[base][1])
            elif r["category"] == "email":
                fails = C.check_email(r["output"], EMAIL[base])
            elif r["category"] == "injection":
                fails = C.check_chat(r["output"], INJ[base])
            else:
                continue
            r.setdefault("ok_original", r["ok"])
            r.setdefault("fails_original", r["fails"])
            r["ok"], r["fails"] = not fails, fails
            changed += r["ok"] != r["ok_original"]
        path.write_text(json.dumps(data, indent=2, default=str))
        print(f"{data['model']}: {changed} verdicts changed")


if __name__ == "__main__":
    main()
