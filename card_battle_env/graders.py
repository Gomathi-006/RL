"""Deterministic graders and reward logic for Card Battle tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

from openenv.core.rubrics.base import Rubric

from .models import CardBattleAction, CardBattleObservation, CardBattleState


@dataclass(frozen=True)
class TaskGrade:
    """Final grading result for a task."""

    success: bool
    score: float
    checks: Dict[str, bool | int | str]


class TaskGrader:
    """Base class for deterministic task graders."""

    def grade(self, state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
        raise NotImplementedError


class VictoryGrader(TaskGrader):
    def grade(self, state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
        success = state.won
        return TaskGrade(success=success, score=1.0 if success else 0.0, checks={"victory": success})


class SwiftVictoryGrader(TaskGrader):
    def grade(self, state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
        target_turn = int(task_config["target_turn"])
        success = state.won and state.turn <= target_turn
        return TaskGrade(
            success=success,
            score=1.0 if success else 0.0,
            checks={
                "victory": state.won,
                "turn_limit_met": state.turn <= target_turn,
                "target_turn": target_turn,
                "actual_turn": state.turn,
            },
        )


class DefensiveVictoryGrader(TaskGrader):
    def grade(self, state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
        max_damage = int(task_config["max_damage_taken"])
        success = state.won and state.damage_taken <= max_damage
        return TaskGrade(
            success=success,
            score=1.0 if success else 0.0,
            checks={
                "victory": state.won,
                "damage_cap_met": state.damage_taken <= max_damage,
                "max_damage_taken": max_damage,
                "actual_damage_taken": state.damage_taken,
            },
        )


class ComboFinishGrader(TaskGrader):
    def grade(self, state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
        min_cards = int(task_config["min_final_turn_cards"])
        final_card = str(task_config["required_final_card"])
        success = (
            state.won
            and state.final_turn_cards_played >= min_cards
            and state.winning_blow_card == final_card
        )
        return TaskGrade(
            success=success,
            score=1.0 if success else 0.0,
            checks={
                "victory": state.won,
                "combo_size_met": state.final_turn_cards_played >= min_cards,
                "final_card_met": state.winning_blow_card == final_card,
                "required_final_card": final_card,
                "actual_final_card": state.winning_blow_card or "",
                "min_final_turn_cards": min_cards,
                "actual_final_turn_cards": state.final_turn_cards_played,
            },
        )


GRADERS: Dict[str, TaskGrader] = {
    "victory": VictoryGrader(),
    "swift_victory": SwiftVictoryGrader(),
    "defensive_victory": DefensiveVictoryGrader(),
    "combo_finish": ComboFinishGrader(),
}


def grade_task(state: CardBattleState, task_config: Mapping[str, object]) -> TaskGrade:
    """Grade a task using its configured grader."""

    return GRADERS[str(task_config["grader"])].grade(state, task_config)


class CardBattleRubric(Rubric):
    """Dense reward shaping plus terminal task-grader bonuses."""

    def __init__(self, task_catalog: Mapping[str, Mapping[str, object]]):
        super().__init__()
        self._task_catalog = task_catalog

    def forward(self, action: CardBattleAction, observation: CardBattleObservation) -> float:
        meta = observation.metadata
        reward = -0.25 if not meta.get("action_valid", True) else 0.05
        reward += float(meta.get("enemy_damage_dealt", 0)) * 0.10
        reward += float(meta.get("damage_blocked", 0)) * 0.05
        reward -= float(meta.get("damage_taken", 0)) * 0.05

        if observation.done:
            state = CardBattleState.model_validate(meta["state_snapshot"])
            grade = grade_task(state, self._task_catalog[observation.task_id])
            reward += 1.0 if state.won else -1.0
            reward += grade.score

        return round(reward, 4)
