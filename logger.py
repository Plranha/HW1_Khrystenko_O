import json
import time
from datetime import datetime, timezone
from pathlib import Path


class TrajectoryLogger:
    def __init__(self, mode: str):
        self.steps = []
        self.mode = mode
        self.start_time = time.monotonic()

    def log_step(self, test_id, step_num, node, input_data, output_data, tool_calls=None):
        self.steps.append({
            "test_id": test_id,
            "step": step_num,
            "node": node,
            "input": input_data,
            "output": output_data,
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": round((time.monotonic() - self.start_time) * 1000, 2),
        })

    def save(self, filepath="trajectory.json"):
        Path(filepath).write_text(json.dumps({
            "mode": self.mode,
            "total_steps": len(self.steps),
            "total_time_ms": round((time.monotonic() - self.start_time) * 1000, 2),
            "trajectory": self.steps,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
