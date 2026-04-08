"""Typed models for the Card Battle environment."""

from typing import Dict, List, Literal, Optional

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class CardBattleAction(Action):
    """Action sent by the agent."""

    action_type: Literal["play_card", "end_turn"] = Field(
        ..., description="Either play a card or end the current turn."
    )
    card_id: Optional[str] = Field(
        default=None,
        description="Required when action_type='play_card'.",
    )


class CardBattleObservation(Observation):
    """Observation returned after reset and each step."""

    task_id: str = Field(..., description="Current task identifier.")
    task_title: str = Field(..., description="Human-readable task name.")
    objective: str = Field(..., description="Task objective for the episode.")
    summary: str = Field(..., description="Readable battle summary.")
    available_actions: List[str] = Field(
        default_factory=list, description="Action strings available to the agent."
    )
    hand: List[str] = Field(default_factory=list, description="Cards currently in hand.")
    player_health: int = Field(..., description="Player health.")
    player_armor: int = Field(..., description="Player armor.")
    player_energy: int = Field(..., description="Player energy available this turn.")
    enemy_health: int = Field(..., description="Enemy health.")
    enemy_intent: int = Field(..., description="Enemy damage planned on next attack.")
    turn: int = Field(..., description="Current player turn number.")
    max_turns: int = Field(..., description="Maximum turns available for the puzzle.")
    objective_status: Dict[str, bool | int | str] = Field(
        default_factory=dict,
        description="Structured grader status values.",
    )


class CardBattleState(State):
    """Internal environment state."""

    task_id: str = Field(..., description="Current task identifier.")
    task_title: str = Field(..., description="Task title.")
    objective: str = Field(..., description="Task objective.")
    phase: Literal["player", "terminal"] = Field(default="player")
    turn: int = Field(default=1, ge=1)
    max_turns: int = Field(default=1, ge=1)
    player_health: int = Field(default=15, ge=0)
    player_armor: int = Field(default=0, ge=0)
    player_energy: int = Field(default=3, ge=0)
    enemy_health: int = Field(default=10, ge=0)
    enemy_attacks: List[int] = Field(default_factory=list)
    enemy_attack_index: int = Field(default=0, ge=0)
    hand: List[str] = Field(default_factory=list)
    deck: List[str] = Field(default_factory=list)
    discard: List[str] = Field(default_factory=list)
    damage_taken: int = Field(default=0, ge=0)
    cards_played_this_turn: int = Field(default=0, ge=0)
    total_cards_played: int = Field(default=0, ge=0)
    last_card_played: Optional[str] = Field(default=None)
    final_turn_cards_played: int = Field(default=0, ge=0)
    winning_blow_card: Optional[str] = Field(default=None)
    won: bool = Field(default=False)
    lost: bool = Field(default=False)
    result_reason: Optional[str] = Field(default=None)

