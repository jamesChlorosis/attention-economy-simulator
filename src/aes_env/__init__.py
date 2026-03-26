"""
Attention Economy Simulator (AES).

OpenEnv-style environment for studying agent behaviors that manage human attention.
"""

from .environment import AES_Environment
from .tasks import load_task_config, list_task_configs
from .baseline import run_baselines
from .grader import grade_episode

__all__ = [
    "AES_Environment",
    "load_task_config",
    "list_task_configs",
    "run_baselines",
    "grade_episode",
]

