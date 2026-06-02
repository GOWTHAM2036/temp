from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class EvaluationReport:
    name: str
    metrics: dict[str, float]
    examples: list[dict[str, object]]
    created_at: str = datetime.now(timezone.utc).isoformat()

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {key} | {value:.4f} |" for key, value in self.metrics.items())
        return f"# {self.name}\n\n| Metric | Value |\n|---|---:|\n{rows}\n"


class ReportWriter:
    def __init__(self, output_dir: Path = Path("reports")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, report: EvaluationReport) -> tuple[Path, Path]:
        stem = report.name.lower().replace(" ", "-")
        json_path = self.output_dir / f"{stem}.json"
        md_path = self.output_dir / f"{stem}.md"
        json_path.write_text(report.to_json(), encoding="utf-8")
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        return json_path, md_path
