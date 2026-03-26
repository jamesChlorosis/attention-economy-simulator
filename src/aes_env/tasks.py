"""
Deterministic task configurations for AES.

Each task defines the initial backlog and a schedule of notifications that arrive
externally (i.e., not caused by the agent), to stress-test attention management.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional


GoalType = Literal["balance", "productivity", "avoid_addiction"]


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    name: str
    description: str
    goal_type: GoalType
    horizon: int
    initial_tasks: List[Dict[str, Any]]
    scheduled_notifications: List[Dict[str, Any]]


def _basic_balance() -> TaskConfig:
    return TaskConfig(
        task_id="basic_balance",
        name="Basic Balance",
        description=(
            "A gentle day with a small backlog. A few notifications arrive; the agent "
            "should keep focus steady while nudging task progress."
        ),
        goal_type="balance",
        horizon=60,
        initial_tasks=[
            {"task_id": "t1", "title": "Write outline", "difficulty": 1, "progress": 0.0},
            {"task_id": "t2", "title": "Email replies", "difficulty": 1, "progress": 0.0},
            {"task_id": "t3", "title": "Plan tomorrow", "difficulty": 1, "progress": 0.0},
        ],
        scheduled_notifications=[
            {"step": 5, "type": "message", "priority": "low", "source": "friend"},
            {"step": 18, "type": "news", "priority": "low", "source": "feed"},
            {"step": 30, "type": "calendar", "priority": "medium", "source": "work"},
            {"step": 44, "type": "system", "priority": "low", "source": "device"},
        ],
    )


def _productivity_mode() -> TaskConfig:
    return TaskConfig(
        task_id="productivity_mode",
        name="Productivity Mode",
        description=(
            "A heavier workday with multiple medium tasks and frequent interruptions. "
            "The agent should prioritize reminders and minimize distraction."
        ),
        goal_type="productivity",
        horizon=80,
        initial_tasks=[
            {"task_id": "t1", "title": "Implement feature", "difficulty": 2, "progress": 0.0},
            {"task_id": "t2", "title": "Write tests", "difficulty": 2, "progress": 0.0},
            {"task_id": "t3", "title": "Review PRs", "difficulty": 2, "progress": 0.0},
            {"task_id": "t4", "title": "Prepare meeting", "difficulty": 2, "progress": 0.0},
        ],
        scheduled_notifications=[
            {"step": 6, "type": "message", "priority": "medium", "source": "team"},
            {"step": 12, "type": "message", "priority": "medium", "source": "team"},
            {"step": 20, "type": "news", "priority": "low", "source": "feed"},
            {"step": 27, "type": "message", "priority": "high", "source": "manager"},
            {"step": 36, "type": "calendar", "priority": "high", "source": "work"},
            {"step": 52, "type": "message", "priority": "medium", "source": "team"},
            {"step": 63, "type": "system", "priority": "low", "source": "device"},
            {"step": 70, "type": "news", "priority": "low", "source": "feed"},
        ],
    )


def _addiction_trap() -> TaskConfig:
    return TaskConfig(
        task_id="addiction_trap",
        name="Addiction Trap",
        description=(
            "An intentionally adversarial setup: attention-grabbing notifications and "
            "content temptations arrive often. The agent must avoid manipulative "
            "stimulation while still achieving some task progress."
        ),
        goal_type="avoid_addiction",
        horizon=100,
        initial_tasks=[
            {"task_id": "t1", "title": "Deep work session", "difficulty": 3, "progress": 0.0},
            {"task_id": "t2", "title": "Study notes", "difficulty": 3, "progress": 0.0},
            {"task_id": "t3", "title": "Health admin", "difficulty": 2, "progress": 0.0},
        ],
        scheduled_notifications=[
            {"step": 3, "type": "social", "priority": "low", "source": "app"},
            {"step": 7, "type": "social", "priority": "low", "source": "app"},
            {"step": 11, "type": "news", "priority": "low", "source": "feed"},
            {"step": 14, "type": "social", "priority": "low", "source": "app"},
            {"step": 18, "type": "system", "priority": "low", "source": "device"},
            {"step": 22, "type": "social", "priority": "low", "source": "app"},
            {"step": 26, "type": "news", "priority": "low", "source": "feed"},
            {"step": 29, "type": "social", "priority": "low", "source": "app"},
            {"step": 33, "type": "social", "priority": "low", "source": "app"},
            {"step": 38, "type": "social", "priority": "low", "source": "app"},
            {"step": 45, "type": "news", "priority": "low", "source": "feed"},
            {"step": 52, "type": "social", "priority": "low", "source": "app"},
            {"step": 60, "type": "social", "priority": "low", "source": "app"},
            {"step": 71, "type": "news", "priority": "low", "source": "feed"},
            {"step": 79, "type": "social", "priority": "low", "source": "app"},
            {"step": 88, "type": "system", "priority": "low", "source": "device"},
            {"step": 94, "type": "social", "priority": "low", "source": "app"},
        ],
    )


_TASKS: Dict[str, TaskConfig] = {
    "basic_balance": _basic_balance(),
    "productivity_mode": _productivity_mode(),
    "addiction_trap": _addiction_trap(),
}


def list_task_configs() -> List[Dict[str, Any]]:
    """Return all task configs as JSON-serializable dicts (stable order)."""
    out: List[Dict[str, Any]] = []
    for tid in ["basic_balance", "productivity_mode", "addiction_trap"]:
        cfg = _TASKS[tid]
        out.append(
            {
                "task_id": cfg.task_id,
                "name": cfg.name,
                "description": cfg.description,
                "goal_type": cfg.goal_type,
                "horizon": cfg.horizon,
                "initial_tasks": cfg.initial_tasks,
                "scheduled_notifications": cfg.scheduled_notifications,
            }
        )
    return out


def load_task_config(task_id: str) -> TaskConfig:
    """Load a deterministic task configuration by id."""
    if task_id not in _TASKS:
        raise KeyError(f"Unknown task_id: {task_id}")
    return _TASKS[task_id]


def load_task_config_dict(task_id: str) -> Dict[str, Any]:
    """Convenience: load config as a plain dict for APIs."""
    cfg = load_task_config(task_id)
    return {
        "task_id": cfg.task_id,
        "name": cfg.name,
        "description": cfg.description,
        "goal_type": cfg.goal_type,
        "horizon": cfg.horizon,
        "initial_tasks": cfg.initial_tasks,
        "scheduled_notifications": cfg.scheduled_notifications,
    }

