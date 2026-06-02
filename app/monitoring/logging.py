from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def new_trace_id() -> str:
    return uuid.uuid4().hex


def log_event(event: str, **fields: object) -> None:
    logging.getLogger("rag_assistant").info(json.dumps({"event": event, **fields}, sort_keys=True))


@dataclass
class TraceTimer:
    trace_id: str
    name: str
    fields: dict[str, object] = field(default_factory=dict)
    started_at: float = field(default_factory=time.perf_counter)

    def finish(self) -> float:
        latency_ms = (time.perf_counter() - self.started_at) * 1000
        log_event(self.name, trace_id=self.trace_id, latency_ms=round(latency_ms, 2), **self.fields)
        return latency_ms


@contextmanager
def traced(name: str, trace_id: str, **fields: object) -> Iterator[TraceTimer]:
    timer = TraceTimer(trace_id=trace_id, name=name, fields=fields)
    try:
        yield timer
    finally:
        timer.finish()
