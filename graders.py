"""Graders for ShadowHeistEnv tasks."""

from __future__ import annotations

from typing import Any, Dict


def _clamp(score: float) -> float:
    return max(0.0, min(1.0, round(score, 4)))


def grade_easy(state: Dict[str, Any]) -> float:
    """Score based on treasure collection progress."""

    collected = float(state.get("collected_treasures", 0))
    return _clamp(min(1.0, collected / 1.0))


def grade_medium(state: Dict[str, Any]) -> float:
    """Reward only safe multi-treasure runs."""

    if bool(state.get("caught", False)):
        return 0.0
    collected = float(state.get("collected_treasures", 0))
    return _clamp(min(1.0, collected / 3.0))


def grade_hard(state: Dict[str, Any]) -> float:
    """Blend treasure completion, safety, and final escape success."""

    collected = float(state.get("collected_treasures", 0))
    remaining = float(state.get("remaining_treasures", 0))
    total = max(collected + remaining, 1.0)
    treasure_score = collected / total
    safety_score = 1.0 if not bool(state.get("caught", False)) else 0.0
    escape_score = 1.0 if bool(state.get("escaped", False)) else 0.0
    return _clamp((0.5 * treasure_score) + (0.2 * safety_score) + (0.3 * escape_score))
