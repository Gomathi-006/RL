"""Hugging Face decision agent with deterministic fallback policies."""

from __future__ import annotations

import random
import re
import heapq
from typing import Any, Dict, Optional

from env import ACTION_SPACE

try:
    from transformers import pipeline
except ImportError:  # pragma: no cover - optional dependency
    pipeline = None


class ShadowHeistDecisionAgent:
    """Use a small text-generation model to propose actions, then validate them."""

    def __init__(
        self,
        model_name: str = "distilgpt2",
        seed: Optional[int] = None,
        use_model: bool = False,
    ) -> None:
        self.model_name = model_name
        self.use_model = use_model
        self._rng = random.Random(seed)
        self._generator = None
        self._recent_positions: list[tuple[int, int]] = []
        self._last_step_count = -1
        if use_model and pipeline is not None:
            try:
                self._generator = pipeline(
                    "text-generation",
                    model=model_name,
                    max_new_tokens=12,
                )
            except Exception:
                self._generator = None

    def decide_action(self, state: Dict[str, Any]) -> str:
        """Choose an action from the current state."""

        self._sync_episode_memory(state)
        fallback_action = self._fallback_policy(state)
        model_action = self._model_action(state)
        if self._is_reasonable_action(state, model_action, fallback_action):
            return model_action
        return fallback_action

    def _model_action(self, state: Dict[str, Any]) -> Optional[str]:
        if self._generator is None:
            return None

        prompt = self._build_prompt(state)
        try:
            outputs = self._generator(prompt)
        except Exception:
            return None

        text = outputs[0].get("generated_text", "")
        for action in ACTION_SPACE:
            if re.search(rf"\b{re.escape(action)}\b", text):
                return action
        return None

    def _fallback_policy(self, state: Dict[str, Any]) -> str:
        player = tuple(state["player_pos"])
        treasures = [tuple(pos) for pos in state.get("treasures", [])]
        guards = [tuple(pos) for pos in state.get("guards", [])]
        exit_pos = tuple(state["exit"])
        remaining_treasures = int(state.get("remaining_treasures", 0))
        detected_steps = int(state.get("detected_steps", 0))
        grid_size = len(state.get("visible_grid", []))

        if player in treasures:
            return "steal"
        if remaining_treasures == 0 and player == exit_pos:
            return "wait"

        if remaining_treasures == 0:
            extraction_move = self._move_toward_directly(player, exit_pos, grid_size)
            if extraction_move is not None:
                return extraction_move
            return "wait"
        if detected_steps > 0 and any(self._distance(player, guard) <= 1 for guard in guards):
            return "hide"

        target = self._select_target(player, treasures, guards, exit_pos, remaining_treasures, grid_size)
        if target is None:
            return self._rng.choice(ACTION_SPACE[:4])

        if detected_steps > 0:
            escape_move = self._best_escape_move(player, guards, grid_size)
            if escape_move is not None:
                return escape_move

        move = self._move_toward_safely(player, target, guards, grid_size)
        if move and self._is_guard_pressure(move, player, guards):
            safer_move = self._best_escape_move(player, guards, grid_size)
            return safer_move or "hide"
        return move or self._rng.choice(ACTION_SPACE[:4])

    def _build_prompt(self, state: Dict[str, Any]) -> str:
        return (
            "You are controlling a thief in a stealth grid game.\n"
            f"Player position: {state['player_pos']}\n"
            f"Visible guards: {state['guards']}\n"
            f"Visible treasures: {state['treasures']}\n"
            f"Exit: {state['exit']}\n"
            f"Detected steps: {state['detected_steps']}\n"
            f"Hidden: {state['hidden']}\n"
            f"Remaining treasures: {state['remaining_treasures']}\n"
            "Choose exactly one action from: "
            + ", ".join(ACTION_SPACE)
            + ".\nBest action:"
        )

    def _is_reasonable_action(
        self,
        state: Dict[str, Any],
        action: Optional[str],
        fallback_action: str,
    ) -> bool:
        if action not in ACTION_SPACE:
            return False

        player = tuple(state["player_pos"])
        treasures = {tuple(pos) for pos in state.get("treasures", [])}
        guards = [tuple(pos) for pos in state.get("guards", [])]
        exit_pos = tuple(state["exit"])
        detected_steps = int(state.get("detected_steps", 0))
        remaining_treasures = int(state.get("remaining_treasures", 0))
        grid_size = len(state.get("visible_grid", []))

        if action == "steal":
            return player in treasures
        if action == "hide":
            return detected_steps > 0 or any(self._distance(player, guard) <= 1 for guard in guards)
        if action == "wait":
            return remaining_treasures == 0 and player == exit_pos
        if action.startswith("move_"):
            next_pos = self._next_position(player, action)
            if next_pos is None or not self._in_bounds(next_pos, grid_size):
                return False
            if action != fallback_action and self._guard_risk(next_pos, guards) > self._guard_risk(player, guards):
                return False
            return True
        return action == fallback_action

    @staticmethod
    def _distance(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _nearest(
        self,
        player: tuple[int, int],
        positions: list[tuple[int, int]],
    ) -> Optional[tuple[int, int]]:
        if not positions:
            return None
        return min(positions, key=lambda pos: self._distance(player, pos))

    def _move_toward_safely(
        self,
        player: tuple[int, int],
        target: tuple[int, int],
        guards: list[tuple[int, int]],
        grid_size: int,
    ) -> Optional[str]:
        if player == target:
            return None

        frontier: list[tuple[float, tuple[int, int]]] = [(0.0, player)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {player: None}
        cost_so_far: dict[tuple[int, int], float] = {player: 0.0}

        while frontier:
            _, current = heapq.heappop(frontier)
            if current == target:
                break

            for _, neighbor in self._ordered_neighbors(current, guards, target, grid_size):
                if neighbor in guards and neighbor != target:
                    continue
                step_cost = (
                    1.0
                    + (self._guard_risk(neighbor, guards) / 25.0)
                    + self._recent_penalty(neighbor)
                )
                new_cost = cost_so_far[current] + step_cost
                if new_cost >= cost_so_far.get(neighbor, float("inf")):
                    continue
                cost_so_far[neighbor] = new_cost
                priority = new_cost + self._distance(neighbor, target)
                came_from[neighbor] = current
                heapq.heappush(frontier, (priority, neighbor))

        if target not in came_from:
            candidates = self._ordered_neighbors(player, guards, target, grid_size)
            return candidates[0][0] if candidates else None

        current = target
        while came_from[current] != player:
            parent = came_from[current]
            if parent is None:
                return None
            current = parent
        return self._action_from_step(player, current)

    def _is_guard_pressure(
        self,
        move: str,
        player: tuple[int, int],
        guards: list[tuple[int, int]],
    ) -> bool:
        deltas = {
            "move_up": (0, -1),
            "move_down": (0, 1),
            "move_left": (-1, 0),
            "move_right": (1, 0),
        }
        dx, dy = deltas[move]
        next_pos = (player[0] + dx, player[1] + dy)
        return any(self._distance(next_pos, guard) <= 1 for guard in guards)

    def _best_escape_move(
        self,
        player: tuple[int, int],
        guards: list[tuple[int, int]],
        grid_size: int,
    ) -> Optional[str]:
        candidates = self._ordered_neighbors(player, guards, None, grid_size)
        if not candidates:
            return None
        best_action, best_pos = candidates[0]
        if self._guard_risk(best_pos, guards) <= self._guard_risk(player, guards):
            return best_action
        return None

    def _best_extraction_move(
        self,
        player: tuple[int, int],
        exit_pos: tuple[int, int],
        guards: list[tuple[int, int]],
        grid_size: int,
    ) -> Optional[str]:
        current_distance = self._distance(player, exit_pos)
        candidates = self._ordered_neighbors(player, guards, exit_pos, grid_size)
        if not candidates:
            return None

        progress_moves = [
            (action, pos)
            for action, pos in candidates
            if self._distance(pos, exit_pos) < current_distance
        ]
        if progress_moves:
            progress_moves.sort(
                key=lambda item: (
                    self._distance(item[1], exit_pos),
                    self._guard_risk(item[1], guards),
                    item[0],
                )
            )
            return progress_moves[0][0]

        return self._move_toward_safely(player, exit_pos, guards, grid_size)

    def _move_toward_for_extraction(
        self,
        player: tuple[int, int],
        target: tuple[int, int],
        guards: list[tuple[int, int]],
        grid_size: int,
    ) -> Optional[str]:
        if player == target:
            return None

        frontier: list[tuple[float, tuple[int, int]]] = [(0.0, player)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {player: None}
        cost_so_far: dict[tuple[int, int], float] = {player: 0.0}

        while frontier:
            _, current = heapq.heappop(frontier)
            if current == target:
                break

            for _, neighbor in self._ordered_neighbors(current, guards, target, grid_size):
                if neighbor in guards and neighbor != target:
                    continue
                step_cost = (
                    1.0
                    + (self._guard_risk(neighbor, guards) / 200.0)
                    + (self._recent_penalty(neighbor) / 2.0)
                )
                new_cost = cost_so_far[current] + step_cost
                if new_cost >= cost_so_far.get(neighbor, float("inf")):
                    continue
                cost_so_far[neighbor] = new_cost
                priority = new_cost + self._distance(neighbor, target)
                came_from[neighbor] = current
                heapq.heappush(frontier, (priority, neighbor))

        if target not in came_from:
            candidates = self._ordered_neighbors(player, guards, target, grid_size)
            return candidates[0][0] if candidates else None

        current = target
        while came_from[current] != player:
            parent = came_from[current]
            if parent is None:
                return None
            current = parent
        return self._action_from_step(player, current)

    def _move_toward_extraction_window(
        self,
        player: tuple[int, int],
        exit_pos: tuple[int, int],
        guards: list[tuple[int, int]],
        grid_size: int,
    ) -> Optional[str]:
        unsafe_cells = {
            (x, y)
            for x in range(grid_size)
            for y in range(grid_size)
            if any(self._distance((x, y), guard) <= 1 for guard in guards)
        }

        frontier: list[tuple[int, int]] = [player]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {player: None}

        while frontier:
            current = frontier.pop(0)
            if current == exit_pos:
                break

            for _, neighbor in self._ordered_neighbors(current, guards, exit_pos, grid_size):
                if neighbor in came_from:
                    continue
                if neighbor != exit_pos and neighbor in unsafe_cells:
                    continue
                came_from[neighbor] = current
                frontier.append(neighbor)

        if exit_pos not in came_from:
            return None

        current = exit_pos
        while came_from[current] != player:
            parent = came_from[current]
            if parent is None:
                return None
            current = parent
        return self._action_from_step(player, current)

    def _move_toward_directly(
        self,
        player: tuple[int, int],
        target: tuple[int, int],
        grid_size: int,
    ) -> Optional[str]:
        candidates = []
        for action, next_pos in self._ordered_neighbors(player, [], target, grid_size):
            if self._distance(next_pos, target) < self._distance(player, target):
                candidates.append((action, next_pos))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (self._distance(item[1], target), item[0]))
        return candidates[0][0]

    def _ordered_neighbors(
        self,
        player: tuple[int, int],
        guards: list[tuple[int, int]],
        target: Optional[tuple[int, int]],
        grid_size: int,
    ) -> list[tuple[str, tuple[int, int]]]:
        candidates = []
        for action, (dx, dy) in {
            "move_up": (0, -1),
            "move_down": (0, 1),
            "move_left": (-1, 0),
            "move_right": (1, 0),
        }.items():
            next_pos = (player[0] + dx, player[1] + dy)
            if not self._in_bounds(next_pos, grid_size):
                continue
            candidates.append((action, next_pos))

        candidates.sort(
            key=lambda item: (
                self._guard_risk(item[1], guards),
                self._distance(item[1], target) if target is not None else 0,
                self._recent_penalty(item[1]),
                item[0],
            )
        )
        return candidates

    def _guard_risk(
        self,
        pos: tuple[int, int],
        guards: list[tuple[int, int]],
    ) -> int:
        if not guards:
            return 0
        distances = sorted(self._distance(pos, guard) for guard in guards)
        nearest = distances[0]
        second = distances[1] if len(distances) > 1 else distances[0]
        return max(0, 4 - nearest) * 100 + max(0, 3 - second) * 10

    def _recent_penalty(self, pos: tuple[int, int]) -> float:
        return float(self._recent_positions.count(pos) * 3)

    def _sync_episode_memory(self, state: Dict[str, Any]) -> None:
        step_count = int(state.get("step_count", 0))
        player = tuple(state["player_pos"])
        if step_count <= self._last_step_count:
            self._recent_positions = []
        self._last_step_count = step_count
        self._recent_positions.append(player)
        if len(self._recent_positions) > 12:
            self._recent_positions.pop(0)

    def _action_from_step(
        self,
        player: tuple[int, int],
        next_pos: tuple[int, int],
    ) -> Optional[str]:
        dx = next_pos[0] - player[0]
        dy = next_pos[1] - player[1]
        mapping = {
            (0, -1): "move_up",
            (0, 1): "move_down",
            (-1, 0): "move_left",
            (1, 0): "move_right",
        }
        return mapping.get((dx, dy))

    def _next_position(
        self,
        player: tuple[int, int],
        action: str,
    ) -> Optional[tuple[int, int]]:
        deltas = {
            "move_up": (0, -1),
            "move_down": (0, 1),
            "move_left": (-1, 0),
            "move_right": (1, 0),
        }
        delta = deltas.get(action)
        if delta is None:
            return None
        dx, dy = delta
        return (player[0] + dx, player[1] + dy)

    def _in_bounds(self, pos: tuple[int, int], grid_size: int) -> bool:
        return 0 <= pos[0] < grid_size and 0 <= pos[1] < grid_size

    def _select_target(
        self,
        player: tuple[int, int],
        treasures: list[tuple[int, int]],
        guards: list[tuple[int, int]],
        exit_pos: tuple[int, int],
        remaining_treasures: int,
        grid_size: int,
    ) -> Optional[tuple[int, int]]:
        if remaining_treasures > 0:
            return self._nearest(player, treasures)

        return exit_pos
