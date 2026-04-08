"""Task catalog for ShadowHeistEnv."""

from __future__ import annotations

from typing import Any, Callable, Dict


def collect_one(state: Dict[str, Any]) -> bool:
    """Collect at least one treasure."""

    return int(state.get("collected_treasures", 0)) >= 1


def safe_heist(state: Dict[str, Any]) -> bool:
    """Collect three treasures without being caught."""

    return int(state.get("collected_treasures", 0)) >= 3 and not bool(state.get("caught", False))


def perfect_escape(state: Dict[str, Any]) -> bool:
    """Collect all treasures and escape safely."""

    return (
        int(state.get("remaining_treasures", 0)) == 0
        and bool(state.get("escaped", False))
        and not bool(state.get("caught", False))
    )


TASKS: Dict[str, Dict[str, Any]] = {
    "collect_one": {
        "description": "Collect at least one treasure before the run ends.",
        "goal": collect_one,
        "grader": "grade_easy",
    },
    "safe_heist": {
        "description": "Collect three treasures without getting caught.",
        "goal": safe_heist,
        "grader": "grade_medium",
    },
    "perfect_escape": {
        "description": "Collect every treasure and reach the exit safely.",
        "goal": perfect_escape,
        "grader": "grade_hard",
    },
}


def get_task(task_name: str) -> Dict[str, Any]:
    """Fetch a task definition by name."""

    if task_name not in TASKS:
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {', '.join(sorted(TASKS))}")
    return TASKS[task_name]


def task_goal(task_name: str) -> Callable[[Dict[str, Any]], bool]:
    """Return the goal predicate for a task."""

    return get_task(task_name)["goal"]
