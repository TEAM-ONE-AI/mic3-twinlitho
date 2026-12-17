"""One virtual process observation per call for an LLM operating via shell tools."""
import argparse
import json
from pathlib import Path
import numpy as np
import twinlitho_workflows as w
from mic3.solver import plan
from v2 import adjoint

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("action", choices=["reference", "hinge", "accept"])
parser.add_argument("--margin", type=float)
parser.add_argument("--reason", required=True)
parser.add_argument("--out", type=Path, default=Path("runs/controller"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
log = args.out / "trace.jsonl"
events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
if (not events) != (args.action == "reference") or (events and events[-1]["action"] == "accept"):
    parser.error("Begin a new run with reference and finish with accept")
if not ((args.action == "hinge" and args.margin is not None and .005 <= args.margin <= .15)
        or (args.action != "hinge" and args.margin is None)):
    parser.error("Only hinge takes --margin in [0.005, 0.15]")
s = w.Settings(family="rings", seed=42)
t = w.layout(s.family, s.seed)
m = w.Model(s)
record = dict(action=args.action, margin=args.margin, reason=args.reason, seed=s.seed, family=s.family)
if args.action == "accept":
    best = max(events, key=lambda e: e["virtual_iou"])
    record["chosen"] = best["file"]
    w.save_json(args.out / "selected.json", json.loads((args.out / best["file"]).read_text()))
else:
    dose = m.inverse(t) if args.action == "reference" else plan(t, m.forward, adjoint(m), args.margin)[0]
    drive = w.run("drive", s, t, dose)
    delta = np.asarray(drive["developed"]) - t
    record.update(file=f"trial-{len(events)}.json", planned_iou=drive["scores"][0][0],
                  virtual_iou=drive["scores"][1][0], missed=int((delta < 0).sum()),
                  excess=int((delta > 0).sum()), rmse=drive["recipe"]["rmse"])
    w.save_json(args.out / record["file"], drive)
with log.open("a") as f:
    print(json.dumps(record), file=f)
print(json.dumps(record))
