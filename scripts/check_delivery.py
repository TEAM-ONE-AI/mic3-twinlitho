"""Reconstruct recipes and sweep gain on frozen, unmodified v2 exposures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import twinlitho_workflows as w


def check() -> list[dict]:
    rows = []
    for family in ("lines", "dots", "rings", "bowtie"):
        s = w.Settings.preset(family=family, seed=2026)
        t = w.layout(family, s.seed)
        for variant in ("v2_qao", "v2_qao_pruned"):
            folder = Path("results") / variant / family
            saved_s, saved_t, d = w.load_result(folder / "inverse.json")
            assert saved_s == s and np.array_equal(t, saved_t)
            drive = w.run("drive", s, t, d)
            assert drive == json.loads((folder / "drive.json").read_text())
            assert w.run("forward", s, t, d) == json.loads((folder / "forward.json").read_text())
            rec = drive["recipe"]
            assert rec == json.loads((folder / "virtual_recipe.json").read_text())
            assert rec["virtual_only"] and not (rec["skipped"] or rec["clipped"])
            assert rec["rmse"] < 1e-14 and all(cmd["blank_during_move"] for cmd in rec["commands"])
            e = np.asarray(drive["exposure"])
            if variant == "v2_qao":
                base = e
            else:
                assert np.all(e[t > 0] >= np.minimum(base[t > 0], 1/.99) - 1e-12)
                assert np.all(e <= base + 1e-12)
            for gain in (.99, .999, 1., 1.001, 1.01):
                rows.append(dict(family=family, variant=variant, gain=gain,
                                 iou=w.score(w.develop(e * gain), t, d)[0],
                                 write_us=round(rec["estimated_us"], 2)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    rows = check()
    path = Path("results/gain_check.csv")
    if parser.parse_args().write:
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
    for g in sorted(set(r["gain"] for r in rows)):
        print(g, [np.mean([r["iou"] for r in rows if r["variant"] == v and r["gain"] == g]).item()
                  for v in ("v2_qao", "v2_qao_pruned")])
