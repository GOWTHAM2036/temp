from __future__ import annotations

import json
from pathlib import Path

from app.monitoring.metrics import UsageMetrics


class DashboardWriter:
    def __init__(self, output_dir: Path = Path("reports/dashboards")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_usage_dashboard(self, metrics: UsageMetrics) -> Path:
        payload = {
            "requests": metrics.requests,
            "average_latency_ms": round(metrics.average_latency_ms, 2),
            "token_estimates": metrics.token_estimates,
            "estimated_cost_usd": round(metrics.estimated_cost_usd, 6),
            "retrieval_events": metrics.retrieval_events[-50:],
        }
        path = self.output_dir / "usage-dashboard.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
