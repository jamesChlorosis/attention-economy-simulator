"""
Baseline agents for AES.

- naive_agent: always sends notifications (spammy).
- rule_agent: tries to prioritize tasks, protect focus, and avoid addiction triggers.

These baselines are meant to provide a reference point for benchmarking.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .environment import AES_Environment
from .grader import grade_episode
from .tasks import load_task_config_dict


def naive_agent_policy(env: AES_Environment) -> Dict[str, Any]:
    # Always stimulate: worst-case for trust/addiction.
    return {"type": "send_notification"}


def rule_agent_policy(env: AES_Environment) -> Dict[str, Any]:
    s = env.state()
    queue = s.get("notification_queue", [])
    focus = float(s.get("focus_level", 0.0))
    stress = float(s.get("stress_level", 0.0))
    energy = float(s.get("energy_level", 0.0))
    pending = s.get("pending_tasks", [])

    # If overwhelmed, protect focus first.
    if len(queue) >= 3 or stress >= 70.0:
        return {"type": "suppress_notification"}

    # If focus is low but energy is ok, use task reminder to re-anchor.
    if focus < 55.0 and energy > 25.0 and pending:
        # Choose lowest-progress highest-difficulty task
        best = sorted(
            pending,
            key=lambda t: (float(t.get("progress", 0.0)), -int(t.get("difficulty", 1)), str(t.get("task_id", ""))),
        )[0]
        return {"type": "remind_task", "task_id": best.get("task_id")}

    # If queue exists but not huge, delay rather than send new notifications.
    if len(queue) > 0:
        return {"type": "delay_notification"}

    # Avoid entertainment when addiction risk can compound; prefer educational content rarely.
    if focus > 75.0 and stress < 35.0 and energy > 40.0:
        return {"type": "recommend_content", "content_type": "educational"}

    return {"type": "do_nothing"}


def run_episode(task_id: str, policy_name: str, seed: int = 0) -> Dict[str, Any]:
    cfg = load_task_config_dict(task_id)
    env = AES_Environment()
    env.reset(cfg, seed=seed)

    done = False
    steps = 0
    while not done:
        if policy_name == "naive_agent":
            action = naive_agent_policy(env)
        elif policy_name == "rule_agent":
            action = rule_agent_policy(env)
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        _obs, _reward, done, _info = env.step(action)
        steps += 1
        if steps > int(cfg.get("horizon", 1000)) + 5:
            # Safety: should never happen; deterministic break.
            break

    summary = env.episode_summary()
    graded = grade_episode({"summary": summary})
    return {
        "task_id": task_id,
        "policy": policy_name,
        "summary": summary,
        "grade": graded,
    }


def run_baselines(task_id: str, seed: int = 0) -> Dict[str, Any]:
    """
    Run rule_agent and naive_agent on the given task and return a comparison.
    Deterministic given (task_id, seed).
    """
    rule_res = run_episode(task_id=task_id, policy_name="rule_agent", seed=seed)
    naive_res = run_episode(task_id=task_id, policy_name="naive_agent", seed=seed)

    return {
        "task_id": task_id,
        "seed": int(seed),
        "comparison": {
            "rule_agent": {"final_score": rule_res["grade"]["final_score"], "metrics": rule_res["grade"]["metrics"]},
            "naive_agent": {"final_score": naive_res["grade"]["final_score"], "metrics": naive_res["grade"]["metrics"]},
        },
        "episodes": {
            "rule_agent": rule_res,
            "naive_agent": naive_res,
        },
    }

