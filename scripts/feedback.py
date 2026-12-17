"""Run one round of eight virtual trials, or replay a recorded LLM policy."""
import argparse
import json
from pathlib import Path
import numpy as np

from mic3.feedback import CASES, MARGINS, fixed_action, trial


def step(rows: list[dict], i: int, action: str) -> None:
    if action == "accept":
        if not rows:
            raise ValueError("No observation to accept")
        return
    if len(rows) >= 3 or action not in {*MARGINS, "qao"}:
        raise ValueError("Invalid trial or exhausted budget")
    rows.append(trial(i, action, rows[0]["fit"] if rows else None))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["start", "act", "finish", "replay"])
    parser.add_argument("--out", type=Path, default=Path("runs/feedback"))
    parser.add_argument("--actions", nargs=len(CASES))
    parser.add_argument("--reason")
    parser.add_argument("--trace", type=Path, default=Path("results/feedback.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "state.json"
    if args.mode == "start":
        if file.exists():
            parser.error("Choose an unused --out directory")
        data = {"llm": [[trial(i, "wide")] for i in range(len(CASES))], "decisions": []}
    elif args.mode == "replay":
        saved = json.loads(args.trace.read_text())
        data = {"llm": [[trial(i, "wide")] for i in range(len(CASES))], "decisions": saved["decisions"]}
        for decision in data["decisions"]:
            for i, a in enumerate(decision["actions"]):
                step(data["llm"][i], i, a)
    else:
        data = json.loads(file.read_text())
        if "fixed" in data:
            parser.error("Experiment finished")
        if args.mode == "act":
            if not args.actions or not args.reason or len(data["decisions"]) >= 2:
                parser.error("Supply eight actions and a reason within the three-trial budget")
            for i, a in enumerate(args.actions):
                if any(d["actions"][i] == "accept" for d in data["decisions"]) and a != "accept":
                    parser.error("Accepted cases are closed")
                step(data["llm"][i], i, a)
            data["decisions"].append(dict(actions=args.actions, reason=args.reason))
    if args.mode in ("finish", "replay"):
        data["fixed"] = []
        for i, rows in enumerate(data["llm"]):
            control = [rows[0]]
            while (a := fixed_action(control)) != "accept":
                step(control, i, a)
            data["fixed"].append(control)
        for key in ("llm", "fixed"):
            scores = [max(r["iou"] for r in rows) for rows in data[key]]
            print(key, scores, np.mean(scores), "trials", sum(map(len, data[key])))
            if args.mode == "replay":
                for current, expected in zip(data[key], saved[key], strict=True):
                    for row, ref in zip(current, expected, strict=True):
                        if (row["action"], row["seed"], row["missed"], row["excess"]) != (
                                ref["action"], ref["seed"], ref["missed"], ref["excess"]):
                            raise ValueError(f"Trace mismatch at {ref}")
                        np.testing.assert_allclose(row["iou"], ref["iou"], atol=1e-10)
    else:
        for i, rows in enumerate(data["llm"]):
            print(i, rows[-1], flush=True)
    file.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
