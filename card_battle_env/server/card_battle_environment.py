"""OpenEnv environment implementation for deterministic card battles."""

from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from ..game import (
    CARD_LIBRARY,
    DEFAULT_TASK_ID,
    TASKS,
    build_initial_state,
    current_enemy_intent,
    draw_cards,
    make_observation,
    summarize,
    terminal_grade,
)
from ..graders import CardBattleRubric
from ..models import CardBattleAction, CardBattleObservation, CardBattleState


class CardBattleEnvironment(Environment[CardBattleAction, CardBattleObservation, CardBattleState]):
    """Short deterministic card-combat puzzles designed for agent evaluation."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._task_catalog = TASKS
        self._state = build_initial_state(DEFAULT_TASK_ID)
        super().__init__(rubric=CardBattleRubric(self._task_catalog))

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: str = DEFAULT_TASK_ID,
        **kwargs: Any,
    ) -> CardBattleObservation:
        del seed, kwargs
        if task_id not in self._task_catalog:
            raise ValueError(
                f"Unknown task_id '{task_id}'. Available tasks: {', '.join(sorted(self._task_catalog))}"
            )

        self._state = build_initial_state(task_id, episode_id=episode_id or str(uuid4()))
        self._reset_rubric()
        observation = make_observation(
            self._state,
            summary=summarize(self._state, extra="Battle reset."),
            metadata={
                "action_valid": True,
                "enemy_damage_dealt": 0,
                "damage_blocked": 0,
                "damage_taken": 0,
                "state_snapshot": self._state.model_dump(),
            },
        )
        observation.reward = 0.0
        return observation

    def step(
        self,
        action: CardBattleAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> CardBattleObservation:
        del timeout_s, kwargs
        if self._state.phase == "terminal":
            raise RuntimeError("Episode is already finished. Call reset() to start a new task.")

        self._state.step_count += 1
        metadata: Dict[str, object] = {
            "action_valid": True,
            "enemy_damage_dealt": 0,
            "damage_blocked": 0,
            "damage_taken": 0,
        }

        if action.action_type == "play_card":
            summary = self._play_card(action, metadata)
        elif action.action_type == "end_turn":
            summary = self._end_turn(metadata)
        else:
            metadata["action_valid"] = False
            summary = f"Unknown action type '{action.action_type}'."

        metadata["state_snapshot"] = self._state.model_dump()
        observation = make_observation(self._state, summarize(self._state, summary), metadata=metadata)
        observation.reward = self._apply_rubric(action, observation)
        return observation

    @property
    def state(self) -> CardBattleState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="CardBattleEnvironment",
            description="Deterministic card-battle task suite for OpenEnv evaluation.",
            version="0.1.0",
        )

    def _play_card(self, action: CardBattleAction, metadata: Dict[str, object]) -> str:
        card_id = action.card_id
        if not card_id:
            metadata["action_valid"] = False
            return "play_card requires a card_id."
        if card_id not in self._state.hand:
            metadata["action_valid"] = False
            return f"Card '{card_id}' is not in hand."

        card = CARD_LIBRARY[card_id]
        if card.cost > self._state.player_energy:
            metadata["action_valid"] = False
            return f"Not enough energy for '{card_id}'."

        self._state.player_energy -= card.cost
        self._state.hand.remove(card_id)
        self._state.discard.append(card_id)
        self._state.cards_played_this_turn += 1
        self._state.total_cards_played += 1
        self._state.last_card_played = card_id

        self._state.player_armor += card.armor
        self._state.player_energy += card.energy

        if card.damage:
            self._state.enemy_health = max(0, self._state.enemy_health - card.damage)
            metadata["enemy_damage_dealt"] = card.damage

        if card.draw:
            draw_cards(self._state, card.draw)

        if self._state.enemy_health <= 0:
            self._state.phase = "terminal"
            self._state.won = True
            self._state.final_turn_cards_played = self._state.cards_played_this_turn
            self._state.winning_blow_card = card_id
            self._state.result_reason = "enemy_defeated"
            metadata["grade"] = terminal_grade(self._state).__dict__
            return f"Played {card_id} and defeated the enemy."

        return f"Played {card_id}."

    def _end_turn(self, metadata: Dict[str, object]) -> str:
        damage = current_enemy_intent(self._state)
        blocked = min(self._state.player_armor, damage)
        taken = max(0, damage - self._state.player_armor)

        self._state.player_health = max(0, self._state.player_health - taken)
        self._state.damage_taken += taken
        self._state.player_armor = 0
        self._state.enemy_attack_index += 1

        metadata["damage_blocked"] = blocked
        metadata["damage_taken"] = taken

        if self._state.player_health <= 0:
            self._state.phase = "terminal"
            self._state.lost = True
            self._state.result_reason = "player_defeated"
            metadata["grade"] = terminal_grade(self._state).__dict__
            return "Ended turn and the enemy defeated you."

        if self._state.turn >= self._state.max_turns:
            self._state.phase = "terminal"
            self._state.lost = True
            self._state.result_reason = "turn_limit_reached"
            metadata["grade"] = terminal_grade(self._state).__dict__
            return "Ended turn and ran out of turns."

        self._state.turn += 1
        self._state.player_energy = 3
        self._state.cards_played_this_turn = 0
        self._state.last_card_played = None
        draw_cards(self._state, 1)
        return "Ended turn and prepared the next hand."

