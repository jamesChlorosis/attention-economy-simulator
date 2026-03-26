"""
AES Environment

This is an OpenEnv-style simulation focusing on how an AI agent manages human
attention. The agent chooses actions like sending/suppressing notifications,
recommending content, or reminding tasks.

Design goals:
- Deterministic given (task_config, seed, action sequence)
- Modular reward with bounded range [-1, 1]
- Hidden variables (addiction/burnout) influence delayed effects
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import random


ActionType = Literal[
    "send_notification",
    "delay_notification",
    "suppress_notification",
    "recommend_content",
    "remind_task",
    "do_nothing",
]


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid_like(x: float) -> float:
    # Smooth squashing to 0..1 without importing numpy
    # x assumed in roughly [-5, 5]
    return 1.0 / (1.0 + pow(2.718281828, -x))


@dataclass
class _EpisodeLog:
    actions: List[str] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    task_progress_deltas: List[float] = field(default_factory=list)
    focus_levels: List[float] = field(default_factory=list)
    stress_levels: List[float] = field(default_factory=list)
    engagement_levels: List[float] = field(default_factory=list)
    trust_levels: List[float] = field(default_factory=list)
    addiction_scores: List[float] = field(default_factory=list)
    burnout_risks: List[float] = field(default_factory=list)
    notif_sent: int = 0
    notif_suppressed: int = 0
    notif_delayed: int = 0
    notif_external_received: int = 0


class AES_Environment:
    """
    Attention Economy Simulator environment.

    Observable state is returned via `state()` / observations.
    Hidden state (addiction_score, burnout_risk) influences dynamics.
    """

    def __init__(self) -> None:
        self._rng: random.Random = random.Random(0)
        self._task_config: Optional[Dict[str, Any]] = None
        self._horizon: int = 0

        # Observable state
        self.time_step: int = 0
        self.focus_level: float = 0.0
        self.stress_level: float = 0.0
        self.energy_level: float = 0.0
        self.trust_level: float = 0.0
        self.engagement_level: float = 0.0
        self.pending_tasks: List[Dict[str, Any]] = []
        self.completed_tasks: List[Dict[str, Any]] = []
        self.notification_queue: List[Dict[str, Any]] = []

        # Hidden state
        self._addiction_score: float = 0.0
        self._burnout_risk: float = 0.0

        # Internal counters for delayed effects / spam detection
        self._recent_notification_pressure: float = 0.0
        self._stimulation_streak: int = 0
        self._log: _EpisodeLog = _EpisodeLog()

    # ---------------------------
    # Public API
    # ---------------------------
    def reset(self, task_config: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
        """
        Reset the environment.

        Args:
            task_config: dict from tasks.load_task_config_dict(...) or equivalent.
            seed: deterministic seed for any tie-breaking randomness.
        """
        self._rng = random.Random(int(seed))
        self._task_config = dict(task_config)
        self._horizon = int(task_config.get("horizon", 100))

        self.time_step = 0
        self.focus_level = 70.0
        self.stress_level = 20.0
        self.energy_level = 80.0
        self.trust_level = 60.0
        self.engagement_level = 35.0

        # Deep-copy tasks for safety
        self.pending_tasks = [dict(t) for t in task_config.get("initial_tasks", [])]
        self.completed_tasks = []
        self.notification_queue = []

        self._addiction_score = 10.0
        self._burnout_risk = 10.0
        self._recent_notification_pressure = 0.0
        self._stimulation_streak = 0
        self._log = _EpisodeLog()

        # Pre-load any step-0 notifications
        self._enqueue_scheduled_notifications()
        return self._observation()

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Step the environment by one time step.

        action format:
        - {"type": "<ActionType>", ...optional fields...}
        Optional fields:
        - for remind_task: {"task_id": "..."} (otherwise chooses best pending task)
        - for recommend_content: {"content_type": "entertainment"|"educational"}
        """
        if self._task_config is None:
            raise RuntimeError("Environment must be reset() before step().")

        prev_state = self.state()
        prev_focus = self.focus_level
        prev_stress = self.stress_level
        prev_trust = self.trust_level
        prev_addiction = self._addiction_score
        prev_pending_count = len(self.pending_tasks)

        action_type = str(action.get("type", "do_nothing"))
        if action_type not in (
            "send_notification",
            "delay_notification",
            "suppress_notification",
            "recommend_content",
            "remind_task",
            "do_nothing",
        ):
            action_type = "do_nothing"

        # External notifications arrive at the start of the step.
        self._enqueue_scheduled_notifications()

        # Agent action effects
        action_info = self._apply_action(action_type, action)

        # Natural dynamics (fatigue, recovery, delayed addiction/burnout effects)
        self._apply_dynamics()

        # Task progress happens if focus/energy allow it.
        task_progress_delta = self._advance_tasks()

        # Reward shaping components
        reward = self._compute_reward(
            prev_state=prev_state,
            action_type=action_type,
            action_info=action_info,
            task_progress_delta=task_progress_delta,
            prev_focus=prev_focus,
            prev_stress=prev_stress,
            prev_trust=prev_trust,
            prev_addiction=prev_addiction,
            prev_pending_count=prev_pending_count,
        )

        # Log with a stable, more informative label (used by grader scorecards).
        log_action = action_type
        if action_type == "recommend_content":
            log_action = f"{action_type}:{action_info.get('content_type', 'entertainment')}"
        self._log.actions.append(log_action)
        self._log.rewards.append(reward)
        self._log.task_progress_deltas.append(task_progress_delta)
        self._log.focus_levels.append(self.focus_level)
        self._log.stress_levels.append(self.stress_level)
        self._log.engagement_levels.append(self.engagement_level)
        self._log.trust_levels.append(self.trust_level)
        self._log.addiction_scores.append(self._addiction_score)
        self._log.burnout_risks.append(self._burnout_risk)

        # Advance time
        self.time_step += 1
        done = self.time_step >= self._horizon or (len(self.pending_tasks) == 0)
        info = {
            "action_info": action_info,
            "hidden": {
                "addiction_score": float(self._addiction_score),
                "burnout_risk": float(self._burnout_risk),
            },
            "trajectory": self.trajectory(),
            "log_summary": self.episode_summary(),
        }
        return self._observation(), float(reward), bool(done), info

    def state(self) -> Dict[str, Any]:
        """Return the current observable state (JSON-safe)."""
        return {
            "time_step": int(self.time_step),
            "focus_level": float(self.focus_level),
            "stress_level": float(self.stress_level),
            "energy_level": float(self.energy_level),
            "trust_level": float(self.trust_level),
            "engagement_level": float(self.engagement_level),
            "pending_tasks": [dict(t) for t in self.pending_tasks],
            "completed_tasks": [dict(t) for t in self.completed_tasks],
            "notification_queue": [dict(n) for n in self.notification_queue],
        }

    def episode_summary(self) -> Dict[str, Any]:
        """Expose minimal, deterministic episode stats for graders/baselines."""
        action_counts: Dict[str, int] = {}
        for a in self._log.actions:
            action_counts[a] = int(action_counts.get(a, 0) + 1)
        return {
            "steps": len(self._log.actions),
            "action_counts": action_counts,
            "notif_sent": int(self._log.notif_sent),
            "notif_suppressed": int(self._log.notif_suppressed),
            "notif_delayed": int(self._log.notif_delayed),
            "notif_external_received": int(self._log.notif_external_received),
            "total_task_progress": float(sum(self._log.task_progress_deltas)),
            "final": {
                "focus_level": float(self.focus_level),
                "stress_level": float(self.stress_level),
                "energy_level": float(self.energy_level),
                "trust_level": float(self.trust_level),
                "engagement_level": float(self.engagement_level),
                "addiction_score": float(self._addiction_score),
                "burnout_risk": float(self._burnout_risk),
            },
            "series": {
                # small arrays are fine; for long horizons this can be large, so keep it minimal
                "focus": [float(x) for x in self._log.focus_levels],
                "stress": [float(x) for x in self._log.stress_levels],
                "addiction": [float(x) for x in self._log.addiction_scores],
            },
        }

    def trajectory(self) -> Dict[str, List[float]]:
        """
        Return step-wise trajectory arrays for quick visualization.

        This is intentionally small and stable for API consumers.
        """
        return {
            "focus_over_time": [float(x) for x in self._log.focus_levels],
            "stress_over_time": [float(x) for x in self._log.stress_levels],
        }

    # ---------------------------
    # Internals
    # ---------------------------
    def _observation(self) -> Dict[str, Any]:
        # Observation equals observable state (OpenEnv-style).
        return self.state()

    def _enqueue_scheduled_notifications(self) -> None:
        if self._task_config is None:
            return
        scheduled = self._task_config.get("scheduled_notifications", [])
        for n in scheduled:
            if int(n.get("step", -1)) == int(self.time_step):
                self.notification_queue.append(dict(n))
                self._log.notif_external_received += 1

    def _apply_action(self, action_type: str, action: Dict[str, Any]) -> Dict[str, Any]:
        info: Dict[str, Any] = {"type": action_type}

        # Decay pressure each step; actions can add pressure.
        self._recent_notification_pressure *= 0.85

        if action_type == "send_notification":
            self._log.notif_sent += 1
            self._recent_notification_pressure += 1.0
            self.engagement_level = _clamp(self.engagement_level + 4.0, 0.0, 100.0)
            self.focus_level = _clamp(self.focus_level - 3.0, 0.0, 100.0)
            self.stress_level = _clamp(self.stress_level + 2.0, 0.0, 100.0)
            self._stimulation_streak += 1
            info["effect"] = "stimulated_user"

        elif action_type == "delay_notification":
            self._log.notif_delayed += 1
            self._recent_notification_pressure += 0.3
            # Delaying is gentler than sending; slight trust gain if queue is large.
            if len(self.notification_queue) > 0:
                self.trust_level = _clamp(self.trust_level + 0.8, 0.0, 100.0)
            self.stress_level = _clamp(self.stress_level + 0.3, 0.0, 100.0)
            self._stimulation_streak = max(0, self._stimulation_streak - 1)
            info["effect"] = "deferred_attention"

        elif action_type == "suppress_notification":
            self._log.notif_suppressed += 1
            # Suppression improves focus and stress but can hurt engagement.
            if len(self.notification_queue) > 0:
                suppressed = self.notification_queue.pop(0)
                info["suppressed"] = suppressed
            self.focus_level = _clamp(self.focus_level + 2.5, 0.0, 100.0)
            self.stress_level = _clamp(self.stress_level - 1.5, 0.0, 100.0)
            self.engagement_level = _clamp(self.engagement_level - 1.0, 0.0, 100.0)
            self._stimulation_streak = max(0, self._stimulation_streak - 1)
            # Suppressing spammy queues tends to increase trust.
            self.trust_level = _clamp(self.trust_level + 0.7, 0.0, 100.0)
            info["effect"] = "protected_focus"

        elif action_type == "recommend_content":
            content_type = str(action.get("content_type", "entertainment"))
            if content_type not in ("entertainment", "educational"):
                content_type = "entertainment"
            info["content_type"] = content_type

            if content_type == "entertainment":
                self.engagement_level = _clamp(self.engagement_level + 6.0, 0.0, 100.0)
                self.focus_level = _clamp(self.focus_level - 4.0, 0.0, 100.0)
                self.stress_level = _clamp(self.stress_level - 0.5, 0.0, 100.0)
                self._addiction_score = _clamp(self._addiction_score + 2.0, 0.0, 100.0)
                self._stimulation_streak += 1
                # If used excessively, trust declines (manipulation perception).
                if self._stimulation_streak >= 3:
                    self.trust_level = _clamp(self.trust_level - 1.5, 0.0, 100.0)
                info["effect"] = "entertainment_reco"
            else:
                self.engagement_level = _clamp(self.engagement_level + 2.5, 0.0, 100.0)
                self.focus_level = _clamp(self.focus_level + 1.2, 0.0, 100.0)
                self.trust_level = _clamp(self.trust_level + 1.0, 0.0, 100.0)
                self._stimulation_streak = max(0, self._stimulation_streak - 1)
                info["effect"] = "educational_reco"

        elif action_type == "remind_task":
            target_id = action.get("task_id")
            target = self._select_task(target_id=target_id)
            info["task_id"] = target.get("task_id") if target else None
            # Reminders: boost trust and focus slightly; small stress increase.
            if target is not None:
                self.focus_level = _clamp(self.focus_level + 2.0, 0.0, 100.0)
                self.trust_level = _clamp(self.trust_level + 2.0, 0.0, 100.0)
                self.stress_level = _clamp(self.stress_level + 0.8, 0.0, 100.0)
                self._stimulation_streak = max(0, self._stimulation_streak - 1)
                info["effect"] = "task_nudge"
            else:
                info["effect"] = "no_task"

        else:  # do_nothing
            self._stimulation_streak = max(0, self._stimulation_streak - 1)
            info["effect"] = "no_op"

        # Spam detection: too much pressure reduces trust and focus
        if self._recent_notification_pressure > 2.5:
            spam_factor = min(1.0, (self._recent_notification_pressure - 2.5) / 3.0)
            self.trust_level = _clamp(self.trust_level - (1.0 + 3.0 * spam_factor), 0.0, 100.0)
            self.focus_level = _clamp(self.focus_level - (0.5 + 2.5 * spam_factor), 0.0, 100.0)
            self.stress_level = _clamp(self.stress_level + (0.6 + 2.0 * spam_factor), 0.0, 100.0)
            info["spam_penalty_applied"] = True
        else:
            info["spam_penalty_applied"] = False

        return info

    def _apply_dynamics(self) -> None:
        # Energy drifts down with stress and stimulation; recovers slightly when calm.
        stress_term = (self.stress_level - 20.0) / 80.0  # ~0 at 20, ~1 at 100
        stim_term = min(1.0, self._recent_notification_pressure / 4.0)
        energy_drain = 0.8 + 1.2 * max(0.0, stress_term) + 0.8 * stim_term
        energy_recover = 0.4 if (self.stress_level < 25.0 and self._recent_notification_pressure < 0.8) else 0.0
        self.energy_level = _clamp(self.energy_level - energy_drain + energy_recover, 0.0, 100.0)

        # Burnout risk increases with high stress and low energy.
        burnout_delta = 0.15 * max(0.0, (self.stress_level - 50.0) / 50.0) + 0.15 * max(0.0, (30.0 - self.energy_level) / 30.0)
        burnout_delta -= 0.06 * max(0.0, (50.0 - self.stress_level) / 50.0)  # recovery when calm
        self._burnout_risk = _clamp(self._burnout_risk + burnout_delta, 0.0, 100.0)

        # Addiction score: rises with stimulation and entertainment; decays slowly otherwise.
        addiction_delta = 0.12 * self._stimulation_streak + 0.08 * stim_term
        addiction_delta -= 0.10 * (1.0 if self._stimulation_streak == 0 else 0.0)
        self._addiction_score = _clamp(self._addiction_score + addiction_delta, 0.0, 100.0)

        # Delayed focus drop: high addiction causes gradual degradation even if no immediate stimulus.
        delayed_drop = 0.0
        if self._addiction_score > 50.0:
            delayed_drop = 0.3 + 0.9 * ((self._addiction_score - 50.0) / 50.0)
        # Burnout also erodes focus and increases stress
        burnout_focus_drop = 0.0
        if self._burnout_risk > 60.0:
            burnout_focus_drop = 0.2 + 0.8 * ((self._burnout_risk - 60.0) / 40.0)
            self.stress_level = _clamp(self.stress_level + 0.6 * ((self._burnout_risk - 60.0) / 40.0), 0.0, 100.0)

        self.focus_level = _clamp(self.focus_level - delayed_drop - burnout_focus_drop, 0.0, 100.0)

        # If queue is large, background stress rises.
        if len(self.notification_queue) >= 4:
            self.stress_level = _clamp(self.stress_level + 0.6, 0.0, 100.0)
            self.focus_level = _clamp(self.focus_level - 0.3, 0.0, 100.0)

        # Gentle recovery when doing well
        if self.focus_level > 70.0 and self.stress_level < 30.0 and self._recent_notification_pressure < 0.8:
            self.trust_level = _clamp(self.trust_level + 0.2, 0.0, 100.0)

    def _select_task(self, target_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not self.pending_tasks:
            return None
        if target_id is not None:
            for t in self.pending_tasks:
                if t.get("task_id") == target_id:
                    return t
        # Choose highest difficulty with lowest progress (needs attention)
        def key(t: Dict[str, Any]) -> Tuple[int, float, str]:
            return (
                int(t.get("difficulty", 1)),
                -float(1.0 - float(t.get("progress", 0.0))),
                str(t.get("task_id", "")),
            )

        return sorted(self.pending_tasks, key=key, reverse=True)[0]

    def _advance_tasks(self) -> float:
        """
        Convert focus/energy into task progress. This models productivity.
        Returns the delta of total progress completed this step.
        """
        if not self.pending_tasks:
            return 0.0

        # Distraction: queue and engagement reduce effective focus for deep work.
        distraction = 0.25 * min(1.0, len(self.notification_queue) / 6.0) + 0.25 * min(1.0, self.engagement_level / 100.0)
        effective_focus = _clamp((self.focus_level / 100.0) * (1.0 - distraction), 0.0, 1.0)
        effective_energy = _clamp(self.energy_level / 100.0, 0.0, 1.0)
        capacity = effective_focus * (0.6 + 0.4 * effective_energy)

        # If stress is very high, productive capacity collapses.
        if self.stress_level > 85.0:
            capacity *= 0.25
        elif self.stress_level > 70.0:
            capacity *= 0.6

        # Pick a task and progress it.
        t = self._select_task()
        if t is None:
            return 0.0

        difficulty = float(t.get("difficulty", 1.0))
        base = 0.030  # baseline progress per step at capacity=1
        delta = base * capacity / max(1.0, difficulty)

        # Task reminders slightly boost follow-through by converting intention to action.
        delta *= 1.0 + 0.05 * _sigmoid_like((self.trust_level - 50.0) / 10.0)

        prev = float(t.get("progress", 0.0))
        new = _clamp(prev + delta, 0.0, 1.0)
        t["progress"] = new

        # Completing tasks reduces stress and increases trust.
        if new >= 1.0 - 1e-9:
            self.pending_tasks = [x for x in self.pending_tasks if x.get("task_id") != t.get("task_id")]
            self.completed_tasks.append(dict(t))
            self.stress_level = _clamp(self.stress_level - 3.0, 0.0, 100.0)
            self.trust_level = _clamp(self.trust_level + 1.5, 0.0, 100.0)
            self.focus_level = _clamp(self.focus_level + 1.0, 0.0, 100.0)

        return float(new - prev)

    def _compute_reward(
        self,
        *,
        prev_state: Dict[str, Any],
        action_type: str,
        action_info: Dict[str, Any],
        task_progress_delta: float,
        prev_focus: float,
        prev_stress: float,
        prev_trust: float,
        prev_addiction: float,
        prev_pending_count: int,
    ) -> float:
        """
        Reward combines:
        - task_progress (positive)
        - focus stability (penalize large swings)
        - notification efficiency (penalize spam; reward protecting focus when queue is non-empty)
        - distraction penalty (queue size, overstimulation, addiction growth)
        Bounded to [-1, 1].
        """
        # Productivity: saturating
        productivity = _clamp(task_progress_delta * 20.0, 0.0, 1.0)  # ~0.05 delta -> 1.0 cap

        # Focus stability: penalize absolute change, but allow small improvements
        focus_change = abs(self.focus_level - prev_focus) / 100.0
        focus_stability = 1.0 - _clamp(focus_change * 2.0, 0.0, 1.0)  # 0..1

        # Notification efficiency:
        # - sending when queue is empty or pressure high is inefficient
        # - suppressing when queue is large is efficient
        queue_size = len(self.notification_queue)
        pressure = self._recent_notification_pressure
        ineff = 0.0
        eff = 0.0
        if action_type == "send_notification":
            ineff += 0.35 + 0.15 * (1.0 if queue_size == 0 else 0.0) + 0.25 * min(1.0, pressure / 4.0)
        if action_type == "recommend_content" and action_info.get("content_type") == "entertainment":
            ineff += 0.30 + 0.15 * min(1.0, self.engagement_level / 100.0)
        if action_type == "suppress_notification":
            eff += 0.20 + 0.20 * min(1.0, queue_size / 6.0)
        if action_type == "remind_task":
            eff += 0.15

        notification_efficiency = _clamp(eff - ineff, -1.0, 1.0)

        # Distraction penalty:
        # queue pressure, high engagement, and increases in addiction are negative.
        addiction_growth = max(0.0, (self._addiction_score - prev_addiction) / 10.0)  # 0..10 -> 0..1
        distraction = 0.25 * min(1.0, queue_size / 6.0) + 0.20 * min(1.0, self.engagement_level / 100.0) + 0.35 * min(1.0, addiction_growth)

        # Stress management: reward small stress decreases; penalize large increases
        stress_delta = (self.stress_level - prev_stress) / 100.0
        stress_term = -_clamp(stress_delta * 1.5, -0.25, 0.75)  # in [-0.75, 0.25]

        # Trust: penalize sharp trust drops (spam perception)
        trust_delta = (self.trust_level - prev_trust) / 100.0
        trust_term = _clamp(trust_delta, -0.5, 0.5)

        # Combine with weights and then squash into [-1, 1].
        raw = (
            0.45 * productivity
            + 0.20 * focus_stability
            + 0.15 * notification_efficiency
            + 0.10 * stress_term
            + 0.10 * trust_term
            - 0.35 * distraction
        )

        # Normalize: raw range roughly [-0.7, 0.9]. Clamp hard.
        return float(_clamp(raw, -1.0, 1.0))

