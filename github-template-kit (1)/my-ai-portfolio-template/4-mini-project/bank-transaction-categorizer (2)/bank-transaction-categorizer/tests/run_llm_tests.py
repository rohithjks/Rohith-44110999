"""Live LLM test harness (uses your GROQ_API_KEY - not run in CI).

Runs the 14 inputs in tests/llm_test_cases.json through the SAME batching /
parsing code the app uses, records pass / fail per case and appends a section
to test-log.md.

  python tests/run_llm_tests.py --prompt categorize_v1      # baseline
  python tests/run_llm_tests.py --prompt categorize_v2      # after the ONE prompt change

A case PASSES when the category is one of the accepted ones AND its status
matches what we want at the chosen threshold (confident rows are auto-
categorised; 'reference only' rows must be held for review).
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import categorizer as c  # noqa: E402

CASES = json.loads((ROOT / "tests" / "llm_test_cases.json").read_text(encoding="utf-8"))


def run_tests(client, model: str, prompt_name: str, threshold: float, batch_size: int) -> dict:
    df = pd.DataFrame({
        "txn_index": range(len(CASES)),
        "narration": [t["narration"] for t in CASES],
        "direction": [t["type"] for t in CASES],
    })
    ai, stats = c.categorize_dataframe(df, client, model, c.load_prompt(prompt_name), batch_size=batch_size)
    rows = []
    for i, case in enumerate(CASES):
        cat, conf = ai.loc[i, "ai_category"], float(ai.loc[i, "confidence"])
        held = cat is None or pd.isna(cat) or conf < threshold
        cat_ok = isinstance(cat, str) and cat in case["expected"]
        status_ok = held == case["must_be_held"]
        rows.append({**case, "got": cat if isinstance(cat, str) else "INVALID", "confidence": round(conf, 2),
                     "held": bool(held), "pass": bool(cat_ok and status_ok)})
    return {"model": model, "prompt": prompt_name, "threshold": threshold, "batch_size": batch_size,
            "stats": stats, "rows": rows, "passed": sum(r["pass"] for r in rows), "total": len(rows)}


def to_markdown(res: dict) -> str:
    s = res["stats"]
    lines = [
        f"\n## Live LLM run - `{res['prompt']}` - {datetime.now():%Y-%m-%d %H:%M}",
        f"- Model: `{res['model']}` | threshold: {res['threshold']} | batch size: {res['batch_size']}",
        f"- Batch JSON validity: **{s['batches_valid_json']}/{s['batches_total']}** batches valid "
        f"({s['batches_retried']} needed a retry); rows without a valid AI result: {s['rows_without_valid_result']}",
        f"- Result: **{res['passed']}/{res['total']} passed**\n",
        "| ID | Narration | Expected | Got | Conf. | Held? | Must hold? | Result |",
        "|----|-----------|----------|-----|-------|-------|------------|--------|",
    ]
    for r in res["rows"]:
        lines.append(f"| {r['id']} | `{r['narration']}` | {'/'.join(r['expected'])} | {r['got']} | {r['confidence']} | "
                     f"{'yes' if r['held'] else 'no'} | {'yes' if r['must_be_held'] else 'no'} | "
                     f"{'PASS' if r['pass'] else 'FAIL'} |")
    if s["issues"]:
        lines += ["", "AI output issues: " + "; ".join(s["issues"][:5])]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="categorize_v1", choices=c.available_prompt_versions())
    ap.add_argument("--model", default=None)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--batch-size", type=int, default=7)
    ap.add_argument("--no-log", action="store_true", help="print only; do not append to test-log.md")
    a = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set (put it in .env - see .env.example).")
    model = a.model or os.getenv("GROQ_MODEL", c.DEFAULT_MODEL)

    res = run_tests(c.make_client(key), model, a.prompt, a.threshold, a.batch_size)
    md = to_markdown(res)
    print(md)
    if not a.no_log:
        with (ROOT / "test-log.md").open("a", encoding="utf-8") as f:
            f.write(md)
        print("Appended to test-log.md")


if __name__ == "__main__":
    main()
