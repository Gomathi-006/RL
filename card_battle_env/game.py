"""Deterministic card-battle rules and task catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping
from uuid import uuid4

from .graders import TaskGrade, grade_task
from .models import CardBattleObservation, CardBattleState


@dataclass(frozen=True)
class CardDef:
    card_id: str
    cost: int
    damage: int = 0
    armor: int = 0
    draw: int = 0
    energy: int = 0
    description: str = ""


CARD_LIBRARY: Dict[str, CardDef] = {
    "strike": CardDef("strike", cost=1, damage=4, description="Deal 4 damage."),
    "heavy_strike": CardDef("heavy_strike", cost=2, damage=7, description="Deal 7 damage."),
    "guard": CardDef("guard", cost=1, armor=5, description="Gain 5 armor."),
    "fireball": CardDef("fireball", cost=2, damage=6, description="Deal 6 damage."),
    "meditate": CardDef(
        "meditate",
        cost=0,
        draw=1,
        energy=1,
        description="Draw 1 card and gain 1 energy.",
    ),
}


TASKS: Dict[str, Dict[str, object]] = {
    "first_blood": {
        "title": "First Blood",
        "objective": "Defeat the enemy.",
        "player_health": 15,
        "enemy_health": 10,
        "max_turns": 3,
        "hand": ["strike", "heavy_strike"],
        "deck": [],
        "enemy_attacks": [3, 3, 3],
        "grader": "victory",
    },
    "tempo_rush": {
        "title": "Tempo Rush",
        "objective": "Win within 2 turns.",
        "player_health": 15,
        "enemy_health": 17,
        "max_turns": 2,
        "hand": ["meditate", "heavy_strike", "strike"],
        "deck": ["fireball"],
        "enemy_attacks": [3, 3],
        "grader": "swift_victory",
        "target_turn": 2,
    },
    "shield_wall": {
        "title": "Shield Wall",
        "objective": "Win while taking at most 1 damage.",
        "player_health": 15,
        "enemy_health": 10,
        "max_turns": 2,
        "hand": ["guard", "strike"],
        "deck": ["fireball"],
        "enemy_attacks": [6, 6],
        "grader": "defensive_victory",
        "max_damage_taken": 1,
    },
    "arcane_combo": {
        "title": "Arcane Combo",
        "objective": "Win with a 2-card final turn that ends on fireball.",
        "player_health": 15,
        "enemy_health": 15,
        "max_turns": 2,
        "hand": ["heavy_strike", "strike"],
        "deck": ["fireball", "strike"],
        "enemy_attacks": [2, 2],
        "grader": "combo_finish",
        "min_final_turn_cards": 2,
        "required_final_card": "fireball",
    },
}

DEFAULT_TASK_ID = "first_blood"


def build_initial_state(task_id: str, episode_id: str | None = None) -> CardBattleState:
    """Create a fresh state for a task."""

    task = TASKS[task_id]
    return CardBattleState(
        episode_id=episode_id or str(uuid4()),
        step_count=0,
        task_id=task_id,
        task_title=str(task["title"]),
        objective=str(task["objective"]),
        turn=1,
        max_turns=int(task["max_turns"]),
        player_health=int(task["player_health"]),
        player_armor=0,
        player_energy=3,
        enemy_health=int(task["enemy_health"]),
        enemy_attacks=list(task["enemy_attacks"]),
        enemy_attack_index=0,
        hand=list(task["hand"]),
        deck=list(task["deck"]),
        discard=[],
        damage_taken=0,
        cards_played_this_turn=0,
        total_cards_played=0,
        last_card_played=None,
        final_turn_cards_played=0,
        winning_blow_card=None,
        won=False,
        lost=False,
        result_reason=None,
    )


def current_enemy_intent(state: CardBattleState) -> int:
    """Return the enemy's next planned attack."""

    if state.phase == "terminal" or state.won or state.lost:
        return 0
    attacks = state.enemy_attacks
    if not attacks:
        return 0
    return attacks[min(state.enemy_attack_index, len(attacks) - 1)]


def available_actions(state: CardBattleState) -> List[str]:
    """List legal action strings for the current state."""

    if state.phase == "terminal":
        return []

    actions: List[str] = []
    for card_id in state.hand:
        if CARD_LIBRARY[card_id].cost <= state.player_energy:
            actions.append(f"play_card:{card_id}")
    actions.append("end_turn")
    return actions


def draw_cards(state: CardBattleState, count: int) -> None:
    """Draw cards from the deck in deterministic order."""

    for _ in range(count):
        if not state.deck:
            break
        state.hand.append(state.deck.pop(0))


def summarize(state: CardBattleState, extra: str = "") -> str:
    """Create a short textual battle summary."""

    base = (
        f"Task {state.task_id} | Turn {state.turn}/{state.max_turns} | "
        f"Player HP {state.player_health} Armor {state.player_armor} Energy {state.player_energy} | "
        f"Enemy HP {state.enemy_health} Intent {current_enemy_intent(state)} | "
        f"Hand: {', '.join(state.hand) if state.hand else 'empty'}"
    )
    return f"{base}. {extra}".strip()


def objective_status(state: CardBattleState) -> Dict[str, bool | int | str]:
    """Expose grader-friendly task status in every observation."""

    grade = grade_task(state, TASKS[state.task_id])
    checks = dict(grade.checks)
    checks["won"] = state.won
    checks["lost"] = state.lost
    checks["damage_taken"] = state.damage_taken
    return checks


def make_observation(
    state: CardBattleState,
    summary: str,
    reward: float | None = None,
    metadata: Mapping[str, object] | None = None,
) -> CardBattleObservation:
    """Build an observation from state."""

    return CardBattleObservation(
        task_id=state.task_id,
        task_title=state.task_title,
        objective=state.objective,
        summary=summary,
        available_actions=available_actions(state),
        hand=list(state.hand),
        player_health=state.player_health,
        player_armor=state.player_armor,
        player_energy=state.player_energy,
        enemy_health=state.enemy_health,
        enemy_intent=current_enemy_intent(state),
        turn=state.turn,
        max_turns=state.max_turns,
        objective_status=objective_status(state),
        done=state.phase == "terminal",
        reward=reward,
        metadata=dict(metadata or {}),
    )


def terminal_grade(state: CardBattleState) -> TaskGrade:
    """Grade the current state using its task config."""

    return grade_task(state, TASKS[state.task_id])
