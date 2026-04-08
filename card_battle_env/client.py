"""Client for the Card Battle OpenEnv server."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import CardBattleAction, CardBattleObservation, CardBattleState


class CardBattleEnv(EnvClient[CardBattleAction, CardBattleObservation, CardBattleState]):
    """Persistent WebSocket client for the Card Battle environment."""

    def _step_payload(self, action: CardBattleAction) -> Dict:
        return {
            "action_type": action.action_type,
            "card_id": action.card_id,
            "metadata": action.metadata,
        }

    def _parse_result(self, payload: Dict) -> StepResult[CardBattleObservation]:
        obs_data = payload.get("observation", {})
        observation = CardBattleObservation(
            task_id=obs_data.get("task_id", ""),
            task_title=obs_data.get("task_title", ""),
            objective=obs_data.get("objective", ""),
            summary=obs_data.get("summary", ""),
            available_actions=obs_data.get("available_actions", []),
            hand=obs_data.get("hand", []),
            player_health=obs_data.get("player_health", 0),
            player_armor=obs_data.get("player_armor", 0),
            player_energy=obs_data.get("player_energy", 0),
            enemy_health=obs_data.get("enemy_health", 0),
            enemy_intent=obs_data.get("enemy_intent", 0),
            turn=obs_data.get("turn", 1),
            max_turns=obs_data.get("max_turns", 1),
            objective_status=obs_data.get("objective_status", {}),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> CardBattleState:
        return CardBattleState.model_validate(payload)
