import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class TrajectoryLogger:
    """Логування повної траєкторії виконання агента у JSON-файл."""

    def __init__(self):
        self.steps: list[dict] = []
        self.session_start = time.monotonic()

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: str,
        output_data: str,
        duration_ms: int,
        agent_name: str = "system",
        tool_calls: Optional[list] = None,
    ) -> None:
        self.steps.append({
            "step_number": step_number,
            "agent_name": agent_name,
            "node_name": node_name,
            "input": str(input_data)[:500],
            "output": str(output_data)[:500],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": duration_ms,
        })

    def reset(self) -> None:
        """Скидає накопичені кроки перед новим запуском."""
        self.steps.clear()
        self.session_start = time.monotonic()

    def save(
        self, 
        filepath: str | Path = "trajectory.json", 
        stop_reason: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        agents_involved = list(dict.fromkeys(s["agent_name"] for s in self.steps))
        payload = {
            "thread_id": thread_id,
            "total_steps": len(self.steps),
            "agents_involved": agents_involved,
            "total_duration_ms": int((time.monotonic() - self.session_start) * 1000),
            "stop_reason": stop_reason or "completed",
            "trajectory": self.steps,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(
            f"Траєкторію збережено: {path} "
            f"(кроків: {len(self.steps)}, агенти: {agents_involved}, статус: {payload['stop_reason']})"
        )