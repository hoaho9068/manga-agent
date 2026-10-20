"""
Run log: every LLM reply, tool call, verification result, and final answer is
appended to logs/<run_id>.jsonl, one JSON object per line. JSONL is used
because a crashed run still leaves every line written before the crash.
"""

import json
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("logs")


class RunLogger:
    def __init__(self, run_id=None, echo=False):
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = LOG_DIR / f"{self.run_id}.jsonl"
        self.echo = echo  # also print a one-line trace to the console
        LOG_DIR.mkdir(exist_ok=True)

    def event(self, kind, **data):
        record = {"time": time.time(), "event": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.echo:
            preview = json.dumps(data, ensure_ascii=False)
            print(f"[{kind}] {preview[:160]}")
