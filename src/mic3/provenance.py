"""Verifiable literature-to-decision provenance logger for Valency MCP."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PROVENANCE_PATH = Path("provenance/provenance.jsonl")


@dataclass(frozen=True)
class ProvenanceRecord:
    """Single paper-grounded scientific or modeling decision."""

    question: str
    citation: str
    passage: str
    conditions: str
    decision_changed: str
    source_url: str = ""
    recorded_at: str = ""

    def normalized(self) -> "ProvenanceRecord":
        ts = self.recorded_at or datetime.now(timezone.utc).isoformat()
        return ProvenanceRecord(
            question=self.question.strip(),
            citation=self.citation.strip(),
            passage=self.passage.strip(),
            conditions=self.conditions.strip(),
            decision_changed=self.decision_changed.strip(),
            source_url=self.source_url.strip(),
            recorded_at=ts,
        )


def log_provenance(
    record: ProvenanceRecord, path: Path | str = DEFAULT_PROVENANCE_PATH
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = record.normalized()
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return out


def export_markdown(
    jsonl_path: Path | str = DEFAULT_PROVENANCE_PATH,
    md_path: Path | str = Path("provenance/PROVENANCE.md"),
) -> Path:
    src = Path(jsonl_path)
    dst = Path(md_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Literature-Grounded Decision Log (Valency MCP)",
        "",
        "Each entry links a scientific question to the cited paper, relevant passage, "
        "applicable experimental conditions, and the concrete code or test decision changed.",
        "",
    ]
    if src.exists():
        entries = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        entries = []

    if not entries:
        lines.append("_No provenance entries recorded yet._")
    else:
        for idx, item in enumerate(entries, start=1):
            lines.extend(
                [
                    f"## {idx}. {item['question']}",
                    f"- **Citation:** {item['citation']}"
                    + (f" ({item['source_url']})" if item.get("source_url") else ""),
                    f"- **Applicable Conditions:** {item['conditions']}",
                    f"- **Evidence Passage:** > {item['passage']}",
                    f"- **Decision Changed:** {item['decision_changed']}",
                    f"- **Recorded:** `{item['recorded_at']}`",
                    "",
                ]
            )
    dst.write_text("\n".join(lines), encoding="utf-8")
    return dst
