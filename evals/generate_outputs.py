"""
evals/generate_outputs.py
=========================
Step 1 of the evaluation. Runs every case in golden_set.json through your real
pipeline and saves what came back to evals/outputs.json:

    actual_output      the reply the user would see
    retrieval_context  the tool outputs the reply was built from (chunks)
    plan, criticality  for debugging

Run this in your MAIN virtual environment (the one that runs the app):

    python evals/generate_outputs.py                 # all cases
    python evals/generate_outputs.py --ids sym-01 fa-02
    python evals/generate_outputs.py --limit 5
    python evals/generate_outputs.py --no-guardrails # test the graph alone

It is resumable: cases already in outputs.json are skipped unless --redo.
Llama3 on CPU can take minutes per case, so you can stop and continue later.

Order tools are deliberately NOT part of the golden set, so this never places
a real order or sends an email.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden_set.json"
OUTPUTS = HERE / "outputs.json"

PAUSE_STAGES = {"doctor_need_location", "need_patient_name"}
AGE_PATTERN = re.compile(r"\b(\d{1,3})\s*(?:years?|yrs?|y/?o)\b", re.IGNORECASE)


def to_chunks(tool_outputs: dict, max_chunks: int = 12) -> list:
    """Splits each tool's text on blank lines so the judge sees ranked passages."""
    chunks = []
    for name, text in (tool_outputs or {}).items():
        parts = [p.strip() for p in re.split(r"\n\s*\n", str(text)) if len(p.strip()) >= 40]
        chunks.extend(f"[{name}] {p}" for p in (parts or [str(text).strip()]) if p)
    return chunks[:max_chunks]


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="only these case ids")
    ap.add_argument("--limit", type=int, help="stop after N cases this run")
    ap.add_argument("--redo", action="store_true", help="re-run cases already saved")
    ap.add_argument("--no-guardrails", action="store_true", help="skip api/safety.py checks")
    args = ap.parse_args()

    from src.graph.graphs import build_graph

    safety = None
    if not args.no_guardrails:
        from api import safety  # noqa: F811

    graph = build_graph()
    cases = load_json(GOLDEN, {"cases": []})["cases"]
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]
    saved = load_json(OUTPUTS, {})

    done = 0
    for case in cases:
        cid = case["id"]
        if cid in saved and not args.redo:
            continue
        if args.limit and done >= args.limit:
            break

        text = case["input"]
        started = time.time()
        record = {"id": cid, "input": text, "status": "ok", "actual_output": "",
                  "retrieval_context": [], "plan": [], "criticality": ""}
        print(f"[{cid}] running ...", flush=True)
        try:
            if safety:
                text = safety.mask_pii(text)
                verdict = safety.check_input(text)
                if not verdict.allowed:
                    record.update(status="blocked_input", actual_output=verdict.message)
            if record["status"] == "ok":
                state = {
                    "user_input": text,
                    "user_age": case.get("age") or (AGE_PATTERN.search(text).group(1) if AGE_PATTERN.search(text) else ""),
                    "forced_tool": None,
                }
                if case.get("city"):
                    state["user_city"] = case["city"]
                    state["user_state"] = case["state"]
                result = graph.invoke(state)
                if result.get("stage") in PAUSE_STAGES:
                    record["status"] = "paused"
                else:
                    reply = result.get("final_response", "")
                    if safety:
                        reply = safety.guard_output(text, reply)
                    record.update(
                        actual_output=reply,
                        retrieval_context=to_chunks(result.get("tool_outputs", {})),
                        plan=result.get("plan", []),
                        criticality=result.get("criticality", ""),
                    )
        except Exception as exc:  # keep going; the failure is recorded
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        record["seconds"] = round(time.time() - started, 1)

        saved[cid] = record
        OUTPUTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{cid}] {record['status']} in {record['seconds']}s", flush=True)
        done += 1

    print(f"Finished. {len(saved)} case(s) saved in {OUTPUTS}")


if __name__ == "__main__":
    main()