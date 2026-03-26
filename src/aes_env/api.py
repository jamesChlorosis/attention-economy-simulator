"""
FastAPI service for AES.

Endpoints:
GET /            - basic info
GET /health      - service health
GET /tasks       - list task configurations
POST /reset      - create a new session
GET /state/{id}  - get current state
POST /step       - step a session
POST /grader     - grade an episode summary
POST /baseline   - run baseline agents on a task
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .baseline import run_baselines
from .environment import AES_Environment
from .grader import grade_episode
from .tasks import list_task_configs, load_task_config_dict


app = FastAPI(title="Attention Economy Simulator (AES)", version="0.1.0")

# In-memory session storage (process-local).
_SESSIONS: Dict[str, AES_Environment] = {}
_SESSION_META: Dict[str, Dict[str, Any]] = {}


class ResetRequest(BaseModel):
    task_id: str = Field(..., description="One of: basic_balance, productivity_mode, addiction_trap")
    seed: int = Field(0, description="Deterministic seed for the environment")


class ResetResponse(BaseModel):
    session_id: str
    task: Dict[str, Any]
    observation: Dict[str, Any]


class StepRequest(BaseModel):
    session_id: str
    action: Dict[str, Any] = Field(..., description='Action dict: {"type": "...", ...}')


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]


class GraderRequest(BaseModel):
    episode: Dict[str, Any] = Field(..., description="Episode summary or wrapper {summary: ...}")


class BaselineRequest(BaseModel):
    task_id: str
    seed: int = 0


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "Attention Economy Simulator (AES)",
        "type": "openenv-style-sim",
        "endpoints": ["/health", "/tasks", "/reset", "/state/{session_id}", "/step", "/grader", "/baseline"],
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok"}


@app.get("/tasks")
def tasks() -> Dict[str, Any]:
    return {"tasks": list_task_configs()}


@app.post("/reset", response_model=ResetResponse)
def reset(req: ResetRequest) -> ResetResponse:
    try:
        cfg = load_task_config_dict(req.task_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    env = AES_Environment()
    obs = env.reset(cfg, seed=req.seed)

    sid = str(uuid.uuid4())
    _SESSIONS[sid] = env
    _SESSION_META[sid] = {"task_id": req.task_id, "seed": int(req.seed)}

    return ResetResponse(session_id=sid, task=cfg, observation=obs)


@app.get("/state/{session_id}")
def state(session_id: str) -> Dict[str, Any]:
    env = _SESSIONS.get(session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Unknown session_id")
    return {"session_id": session_id, "meta": _SESSION_META.get(session_id, {}), "state": env.state()}


@app.post("/step", response_model=StepResponse)
def step(req: StepRequest) -> StepResponse:
    env = _SESSIONS.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail="Unknown session_id")

    obs, reward, done, info = env.step(req.action)
    info = dict(info)
    if done:
        # Keep session around for introspection; client can just create a new one.
        info["episode_summary"] = env.episode_summary()

    return StepResponse(observation=obs, reward=float(reward), done=bool(done), info=info)


@app.post("/grader")
def grader(req: GraderRequest) -> Dict[str, Any]:
    return grade_episode(req.episode)


@app.post("/baseline")
def baseline(req: BaselineRequest) -> Dict[str, Any]:
    # Deterministic comparison; useful smoke test.
    try:
        _ = load_task_config_dict(req.task_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    res = run_baselines(task_id=req.task_id, seed=req.seed)
    rule_summary = res["episodes"]["rule_agent"]["summary"]["final"]
    naive_summary = res["episodes"]["naive_agent"]["summary"]["final"]
    return {
        "rule_agent": {
            "score": float(res["comparison"]["rule_agent"]["final_score"]),
            "final_trust": float(rule_summary.get("trust_level", 0.0)),
            "final_addiction": float(rule_summary.get("addiction_score", 0.0)),
        },
        "naive_agent": {
            "score": float(res["comparison"]["naive_agent"]["final_score"]),
            "final_trust": float(naive_summary.get("trust_level", 0.0)),
            "final_addiction": float(naive_summary.get("addiction_score", 0.0)),
        },
    }

