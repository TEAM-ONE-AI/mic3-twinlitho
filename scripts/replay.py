"""Replay decisions from the live LLM session, with no inference or external API."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

Path("runs").mkdir(exist_ok=True)
folder = tempfile.mkdtemp(prefix="replay-", dir="runs")
for line in Path("results/controller.jsonl").read_text().splitlines():
    e = json.loads(line)
    cmd = [sys.executable, "scripts/controller.py", e["action"], "--out", folder, "--reason", e["reason"]]
    if e.get("margin") is not None:
        cmd.extend(["--margin", str(e["margin"])])
    observation = json.loads(subprocess.check_output(cmd))
    print(observation)
    if e["action"] == "accept":
        assert observation["chosen"] == e["chosen"]
    else:
        assert abs(observation["virtual_iou"] - e["virtual_iou"]) < 1e-8
print("Replay matched in", folder)
