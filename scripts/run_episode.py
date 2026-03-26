"""
Quick runner for AES episodes.

Usage:
  python scripts/run_episode.py --task basic_balance --policy rule_agent --seed 0
  python scripts/run_episode.py --task addiction_trap --policy naive_agent --seed 0 --pretty
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from aes_env.baseline import run_episode  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one deterministic AES episode.")
    parser.add_argument(
        "--task",
        type=str,
        default="basic_balance",
        choices=["basic_balance", "productivity_mode", "addiction_trap"],
        help="Task config id",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="rule_agent",
        choices=["rule_agent", "naive_agent"],
        help="Policy to run",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result: Dict[str, Any] = run_episode(task_id=args.task, policy_name=args.policy, seed=args.seed)
    if args.pretty:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()

